"""AI assistance: our own pipeline around two pretrained models.

- YOLOE-11-seg (Ultralytics, open-vocabulary) suggests boxes + masks for whatever
  labels the project defines. The label names are turned into text embeddings
  (MobileCLIP text encoder), so new classes work without retraining.
- MobileSAM turns user clicks (positive / negative points) and/or a rough box into one mask.

Only the raw forward passes come from the library. Device choice, the label ->
embedding cache, thresholds, mask -> polygon -> box conversion and the
image-embedding cache are written here.
"""
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", "./weights")).resolve()
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "yoloe-11s-seg.pt")
TEXT_ENCODER = "mobileclip_blt.ts"  # downloaded by Ultralytics on first use
SAM_WEIGHTS = os.getenv("SAM_WEIGHTS", "mobile_sam.pt")


def pick_device() -> str:
    if os.getenv("DEVICE"):
        return os.environ["DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------- geometry helpers (our own) ----------
def mask_to_polygon(mask: np.ndarray, epsilon_frac: float = 0.004) -> list[float] | None:
    """Largest outer contour of a binary mask, simplified, as a flat [x1, y1, ...] list."""
    m = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None
    eps = epsilon_frac * cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return [round(float(v), 1) for xy in c for v in xy]


def polygon_to_bbox(poly: list[float]) -> list[float]:
    xs, ys = poly[0::2], poly[1::2]
    x0, y0 = min(xs), min(ys)
    return [round(x0, 1), round(y0, 1), round(max(xs) - x0, 1), round(max(ys) - y0, 1)]


def clean_labels(labels: list[str]) -> list[str]:
    """Project labels -> prompt list: stripped, non-empty, no duplicates (case-insensitive), order kept."""
    seen, out = set(), []
    for l in labels:
        l = l.strip()
        if l and l.lower() not in seen:
            seen.add(l.lower())
            out.append(l)
    return out


# ---------- model manager ----------
class Assistant:
    def __init__(self):
        self.device = pick_device()
        self._yolo = None
        self._sam = None
        self._sam_image = None  # path of the image whose embedding is cached
        self._pe_cache: dict[tuple, torch.Tensor] = {}  # label tuple -> text embeddings
        self._active_labels: tuple | None = None  # labels the detector is currently set to
        self._lock = threading.Lock()

    def _weights(self, name: str) -> str:
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        local = WEIGHTS_DIR / name
        if local.exists():
            return str(local)
        # Ultralytics downloads known weights by name into the working directory;
        # we then move them into WEIGHTS_DIR so they are kept.
        from ultralytics.utils.downloads import attempt_download_asset
        path = Path(attempt_download_asset(name))
        if path.resolve() != local:
            path.replace(local)
        return str(local)

    @property
    def yolo(self):
        if self._yolo is None:
            from ultralytics import YOLOE
            from ultralytics.utils import SETTINGS
            # Ultralytics looks for the text encoder in its weights_dir; point it at ours
            # so the 600 MB file is downloaded once and kept with the other weights.
            self._weights(TEXT_ENCODER)
            if str(SETTINGS["weights_dir"]) != str(WEIGHTS_DIR):
                SETTINGS.update({"weights_dir": str(WEIGHTS_DIR)})
            self._yolo = YOLOE(self._weights(YOLO_WEIGHTS))
        return self._yolo

    def _set_labels(self, labels: list[str]) -> float:
        """Point the open-vocabulary detector at these labels. Text embeddings are cached
        per label set, so only the first request after a label change pays for the encoder.
        Returns the encoding time in ms (0 when cached)."""
        key = tuple(labels)
        if key == self._active_labels:
            return 0.0
        t0 = time.perf_counter()
        pe = self._pe_cache.get(key)
        if pe is None:
            # cache_clip_model keeps the text encoder in memory between label changes
            pe = self.yolo.model.get_text_pe(labels, cache_clip_model=True)
            if len(self._pe_cache) > 16:
                self._pe_cache.pop(next(iter(self._pe_cache)))
            self._pe_cache[key] = pe
        self.yolo.set_classes(labels, pe)
        self._active_labels = key
        return (time.perf_counter() - t0) * 1000

    @property
    def sam(self):
        if self._sam is None:
            from ultralytics.models.sam import Predictor as SAMPredictor
            self._sam = SAMPredictor(overrides=dict(
                task="segment", mode="predict", imgsz=1024, conf=0.25,
                model=self._weights(SAM_WEIGHTS), device=self.device,
                save=False, verbose=False))
        return self._sam

    def status(self) -> dict:
        return {"device": self.device, "yolo_loaded": self._yolo is not None,
                "sam_loaded": self._sam is not None,
                "active_labels": list(self._active_labels or []),
                "yolo_weights": YOLO_WEIGHTS, "sam_weights": SAM_WEIGHTS}

    def suggest(self, image_path: str, project_classes: list[str], conf: float = 0.25,
                iou: float = 0.6, max_det: int = 100) -> dict:
        """Run YOLOE-seg prompted with the project's labels on one image and return
        suggestions in our annotation format."""
        t0 = time.perf_counter()
        labels = clean_labels(project_classes)
        if not labels:
            return {"suggestions": [], "ms": 0, "encode_ms": 0,
                    "note": "Add at least one label to the project so the AI knows what to look for."}
        with self._lock:
            encode_ms = self._set_labels(labels)
            res = self.yolo.predict(image_path, conf=conf, iou=iou, max_det=max_det,
                                    device=self.device, retina_masks=True, verbose=False)[0]
        out = self._to_suggestions(res, labels, "yolo")
        return {"suggestions": out, "ms": round((time.perf_counter() - t0) * 1000),
                "encode_ms": round(encode_ms)}

    def _to_suggestions(self, res, names: list[str], source: str) -> list[dict]:
        out = []
        masks = res.masks.data.cpu().numpy() if res.masks is not None else None
        for i, box in enumerate(res.boxes):
            x0, y0, x1, y1 = box.xyxy[0].tolist()
            poly = mask_to_polygon(masks[i]) if masks is not None else None
            bbox = polygon_to_bbox(poly) if poly else [round(x0, 1), round(y0, 1),
                                                        round(x1 - x0, 1), round(y1 - y0, 1)]
            out.append({"class_name": names[int(box.cls)], "bbox": bbox, "polygon": poly,
                        "source": source, "score": round(float(box.conf), 3)})
        return out

    def similar(self, ref_path: str, box: list[float], class_name: str, targets: list[str],
                conf: float = 0.3, max_det: int = 100):
        """"Find similar": one example box on a reference image becomes a visual prompt
        embedding, and the detector looks for that kind of object in each target image.
        Yields (target, suggestions, ms) one image at a time."""
        import numpy as np
        x, y, w, h = box
        prompt = dict(bboxes=np.array([[x, y, x + w, y + h]], dtype=np.float32), cls=np.array([0]))
        with self._lock:
            self._active_labels = None  # the detector is re-pointed at text labels on the next suggest()
            for k, target in enumerate(targets):
                t0 = time.perf_counter()
                kw = dict(conf=conf, iou=0.6, max_det=max_det, device=self.device, retina_masks=True, verbose=False)
                if k == 0:  # computes the example's embedding once and keeps it in the detector
                    res = self.yolo.predict(target, refer_image=ref_path, visual_prompts=prompt, **kw)[0]
                else:
                    res = self.yolo.predict(target, **kw)[0]
                yield target, self._to_suggestions(res, [class_name], "yolo"), round((time.perf_counter() - t0) * 1000)

    def click_mask(self, image_path: str, points: list[list[float]] | None = None,
                   labels: list[int] | None = None, box: list[float] | None = None) -> dict:
        """One object from prompts: clicks (label 1 = part of the object, 0 = not part of it)
        and/or a rough box [x, y, w, h]. The image embedding is cached, so only the first
        prompt on an image pays for the encoder."""
        t0 = time.perf_counter()
        kw = {}
        if points:
            kw["points"], kw["labels"] = [points], [labels]
        if box:
            x, y, w, h = box
            kw["bboxes"] = [x, y, x + w, y + h]
        if not kw:
            raise ValueError("need points or a box")
        with self._lock:
            if self._sam_image != image_path:
                self.sam.set_image(image_path)
                self._sam_image = image_path
            res = self.sam(**kw)[0]
        if res.masks is None or len(res.masks.data) == 0:
            return {"polygon": None, "bbox": None, "ms": round((time.perf_counter() - t0) * 1000)}
        poly = mask_to_polygon(res.masks.data[0].cpu().numpy())
        return {"polygon": poly, "bbox": polygon_to_bbox(poly) if poly else None,
                "source": "sam", "ms": round((time.perf_counter() - t0) * 1000)}


assistant = Assistant()
