"""Which open-vocabulary detector should pre-label? A side-by-side benchmark.

All four detectors take label names as text and find those objects, with no training:
  yoloe       YOLOE-11s-seg, the one the app uses (through backend/app/ai.py)
  yoloworld   YOLO-World v2 small (Ultralytics)
  gdino       Grounding DINO tiny (Hugging Face transformers)
  owlv2       OWLv2 base, patch16 ensemble (Hugging Face transformers)

They run on the same images from the generalization datasets (domains and classes
outside COCO, see eval_generalization.py), with the same plain-word labels, and are
scored with the same COCO box AP. Speed is measured per image on this machine.

    pip install transformers            # only needed for gdino / owlv2
    python eval/eval_detectors.py --n 50 --out eval/results/detectors
"""
import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from eval_generalization import DATASETS, download, yolo_to_coco
from eval_models import Assistant, run_coco_eval
from run_info import save_run_info


# ---------- detectors: each returns [(label index, [x, y, w, h], score), ...] ----------
class YOLOEDet:
    name = "yoloe"

    def __init__(self, device):
        self.ai = Assistant()

    def __call__(self, path, labels):
        r = self.ai.suggest(path, labels, conf=0.001, max_det=100)
        return [(labels.index(s["class_name"]), s["bbox"], s["score"]) for s in r["suggestions"]]


class YOLOWorldDet:
    name = "yoloworld"

    def __init__(self, device):
        from ultralytics import YOLOWorld
        self.m, self.device, self.labels = YOLOWorld("yolov8s-worldv2.pt"), device, None

    def __call__(self, path, labels):
        if labels != self.labels:
            self.m.set_classes(labels)
            self.labels = labels
        r = self.m.predict(path, conf=0.001, max_det=100, device=self.device, verbose=False)[0]
        out = []
        for b in r.boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            out.append((int(b.cls), [x0, y0, x1 - x0, y1 - y0], float(b.conf)))
        return out


def _label_index(text: str, labels: list[str]) -> int | None:
    """Grounding DINO returns the matched phrase; map it back onto our label list."""
    t = text.strip().lower()
    low = [l.lower() for l in labels]
    if t in low:
        return low.index(t)
    hits = [i for i, l in enumerate(low) if l in t or t in l]
    return max(hits, key=lambda i: len(low[i])) if hits else None


class GDinoDet:
    name = "gdino"
    model_id = "IDEA-Research/grounding-dino-tiny"

    def __init__(self, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.device = torch, ("cpu" if device == "mps" else device)  # some ops are missing on MPS
        self.proc = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device).eval()

    def __call__(self, path, labels):
        img = Image.open(path).convert("RGB")
        text = ". ".join(l.lower() for l in labels) + "."
        inputs = self.proc(images=img, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        kw = dict(target_sizes=[img.size[::-1]], text_threshold=0.05)
        try:
            res = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.05, **kw)[0]
        except TypeError:  # older transformers
            res = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=0.05, **kw)[0]
        names = res.get("text_labels") or res.get("labels")
        dets = []
        for box, score, name in zip(res["boxes"].tolist(), res["scores"].tolist(), names):
            k = _label_index(str(name), labels)
            if k is not None:
                x0, y0, x1, y1 = box
                dets.append((k, [x0, y0, x1 - x0, y1 - y0], float(score)))
        return sorted(dets, key=lambda d: -d[2])[:100]


class OWLv2Det:
    name = "owlv2"
    model_id = "google/owlv2-base-patch16-ensemble"

    def __init__(self, device):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.device = torch, ("cpu" if device == "mps" else device)
        self.proc = Owlv2Processor.from_pretrained(self.model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(self.device).eval()

    def __call__(self, path, labels):
        img = Image.open(path).convert("RGB")
        inputs = self.proc(text=[[f"a photo of a {l}" for l in labels]], images=img, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        # (height, width) as in the official OWLv2 example: current transformers scales to the
        # padded square itself. Very old versions (no _scale_boxes) scale by the size given, so
        # they need the padded square's side instead.
        from transformers.models.owlv2 import image_processing_owlv2 as ip
        size = [img.height, img.width] if hasattr(ip, "_scale_boxes") else [max(img.size)] * 2
        res = self.proc.image_processor.post_process_object_detection(
            out, threshold=0.01, target_sizes=self.torch.tensor([size]))[0]
        dets = []
        for box, score, k in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            x0, y0, x1, y1 = box
            x1, y1 = min(x1, img.width), min(y1, img.height)
            dets.append((int(k), [x0, y0, x1 - x0, y1 - y0], float(score)))
        return sorted(dets, key=lambda d: -d[2])[:100]


DETECTORS = {d.name: d for d in (YOLOEDet, YOLOWorldDet, GDinoDet, OWLv2Det)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="images per dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--detectors", default=",".join(DETECTORS))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--data", default="eval/data/generalization")
    ap.add_argument("--out", default="eval/results/detectors")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = Assistant().device

    # same images and ground truth for every detector
    sets = {}
    for name in args.datasets.split(","):
        d = download(name, Path(args.data))
        data = yolo_to_coco(d, DATASETS[name]["names"], args.n, args.seed)
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = data
            gt.createIndex()
        sets[name] = (data, gt, [c.replace("_", " ") for c in DATASETS[name]["names"]])

    results = {}
    for dname in args.detectors.split(","):
        try:
            det = DETECTORS[dname](device)
        except Exception as e:  # missing package or weights: skip it, say why
            print(f"skip {dname}: {e}")
            results[dname] = {"error": str(e)}
            continue
        results[dname] = {}
        for sname, (data, gt, labels) in sets.items():
            res, ms = [], []
            try:
                det(data["images"][0]["file_name"], labels)  # warm-up (model load, label encoding)
            except Exception as e:  # e.g. a text encoder that cannot be downloaded
                print(f"skip {dname}: {e}")
                results[dname] = {"error": str(e)}
                break
            for info in data["images"]:
                t0 = time.perf_counter()
                dets = det(info["file_name"], labels)
                ms.append((time.perf_counter() - t0) * 1000)
                res += [{"image_id": info["id"], "category_id": k + 1, "bbox": [round(v, 1) for v in b], "score": round(s, 4)}
                        for k, b, s in dets]
            with contextlib.redirect_stdout(io.StringIO()):
                box = run_coco_eval(gt, res, "bbox")
            results[dname][sname] = {"AP": box["AP"], "AP50": box["AP50"], "AR100": box["AR100"],
                                     "ms_per_image": round(float(np.median(ms)), 1), "images": len(data["images"])}
            r = results[dname][sname]
            print(f"{dname:10s} {sname:17s} AP50 {r['AP50']:.3f}  AP {r['AP']:.3f}  {r['ms_per_image']:.0f} ms/img")
        del det
    (out / "detectors.json").write_text(json.dumps({"device": device, "results": results}, indent=2))
    save_run_info(out, "eval_detectors.py", {"detectors": list(results), "datasets": list(sets), "images_per_dataset": args.n,
                                             "seed": args.seed, "score_threshold": "lowest each model allows (0.001-0.05)",
                                             "metric": "COCO box AP, median latency after warm-up"}, device)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ok = [d for d in results if "error" not in results[d]]
        names = list(sets)
        x = np.arange(len(names))
        wbar = 0.8 / max(len(ok), 1)
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        for i, d in enumerate(ok):
            ax[0].bar(x + i * wbar - 0.4 + wbar / 2, [results[d][s]["AP50"] for s in names], wbar, label=d)
        ax[0].set_xticks(x, names)
        ax[0].set(title="Zero-shot box AP50 (same labels, same images)", ylim=(0, 1))
        ax[0].legend()
        for d in ok:
            ax[1].scatter([np.mean([results[d][s]["ms_per_image"] for s in names])],
                          [np.mean([results[d][s]["AP50"] for s in names])], s=60, label=d)
        ax[1].set(title=f"Speed vs quality ({device})", xlabel="ms per image (median)", ylabel="mean AP50", xscale="log")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(out / "detectors.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
