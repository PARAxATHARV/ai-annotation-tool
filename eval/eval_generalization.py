"""Does the AI assistance generalise to new image types and new classes?

Runs the app's own pipeline (backend/app/ai.py) on public datasets from domains and
classes that are NOT in COCO, the data the models were mostly trained on. Each dataset
is treated like a new user project: the only thing the app gets is the dataset's
label names, typed as plain words (e.g. "back_left_door" -> "back left door").

Datasets (Ultralytics public releases, downloaded automatically, YOLO format):
  crack-seg         concrete / road cracks                (masks, 1 class)
  carparts-seg      car body parts                        (masks, 23 classes)
  african-wildlife  buffalo, elephant, rhino, zebra       (boxes, 4 classes)
  medical-pills     pills on a tray                       (boxes, 1 class)

For each: box AP / AP50 (and mask AP for the mask datasets) of the zero-shot
pre-labels, precision / recall at the editor's default confidence, and for mask
datasets the MobileSAM rough-box -> mask IoU (what the "box -> mask" tool gives).

    python eval/eval_generalization.py --n 100 --out eval/results/generalization
"""
import argparse
import contextlib
import io
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_models import SAM_WEIGHTS, YOLO_WEIGHTS, Assistant, poly_to_rle, precision_recall, run_coco_eval  # noqa: E402
from run_info import save_run_info  # noqa: E402

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/{}.zip"
DATASETS = {
    "crack-seg": {"names": ["crack"], "masks": True},
    "carparts-seg": {"names": ["back_bumper", "back_door", "back_glass", "back_left_door", "back_left_light",
                               "back_light", "back_right_door", "back_right_light", "front_bumper", "front_door",
                               "front_glass", "front_left_door", "front_left_light", "front_light",
                               "front_right_door", "front_right_light", "hood", "left_mirror", "object",
                               "right_mirror", "tailgate", "trunk", "wheel"], "masks": True},
    "african-wildlife": {"names": ["buffalo", "elephant", "rhino", "zebra"], "masks": False},
    "medical-pills": {"names": ["pill"], "masks": False},
}
COCO_80 = {"elephant", "zebra"}  # the only classes above that a COCO-only detector knows


def download(name: str, root: Path) -> Path:
    d = root / name
    if (d / "images").exists():
        return d
    root.mkdir(parents=True, exist_ok=True)
    z = root / f"{name}.zip"
    if not z.exists():
        print("downloading", name)
        urllib.request.urlretrieve(URL.format(name), z)
    with zipfile.ZipFile(z) as f:
        top = {n.split("/")[0] for n in f.namelist()}
        f.extractall(root if top == {name} else d)  # some zips have a top folder, some don't
    return d


def yolo_to_coco(d: Path, names: list[str], n: int, seed: int) -> dict:
    """Ground truth from YOLO txt labels (val split, fixed random sample) as a COCO dict."""
    imgs = sorted((d / "images" / "val").glob("*.*"))
    random.Random(seed).shuffle(imgs)
    coco = {"images": [], "annotations": [], "categories": [{"id": k + 1, "name": c} for k, c in enumerate(names)]}
    for p in imgs:
        lab = d / "labels" / "val" / (p.stem + ".txt")
        if not lab.exists() or not lab.read_text().strip():
            continue
        w, h = Image.open(p).size
        iid = len(coco["images"]) + 1
        coco["images"].append({"id": iid, "file_name": str(p), "width": w, "height": h})
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c, xs = int(v[0]), [float(x) for x in v[1:]]
            if len(xs) == 4:  # box: cx cy w h
                cx, cy, bw, bh = xs[0] * w, xs[1] * h, xs[2] * w, xs[3] * h
                bbox, seg = [cx - bw / 2, cy - bh / 2, bw, bh], []
                area = bw * bh
            else:  # polygon
                poly = [x * (w if i % 2 == 0 else h) for i, x in enumerate(xs)]
                px, py = poly[0::2], poly[1::2]
                bbox = [min(px), min(py), max(px) - min(px), max(py) - min(py)]
                seg = [poly]
                area = float(mask_utils.area(poly_to_rle(poly, h, w)))
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid, "category_id": c + 1,
                                        "bbox": bbox, "segmentation": seg, "area": area, "iscrowd": 0})
        if len(coco["images"]) >= n:
            break
    return coco


def best_f1(gt, by_img, grid=(0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)) -> dict:
    """Precision / recall at the confidence with the best F1 on this dataset."""
    def f1(r):
        return 2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"]) if r["precision"] + r["recall"] else 0.0
    best = max((precision_recall(gt, by_img, c) for c in grid), key=f1)
    return {**best, "f1": round(f1(best), 4)}


def evaluate(ai: Assistant, name: str, cfg: dict, d: Path, n: int, seed: int) -> dict:
    labels = [c.replace("_", " ") for c in cfg["names"]]  # plain words, as a user would type them
    data = yolo_to_coco(d, cfg["names"], n, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = data
        gt.createIndex()
    box_res, seg_res, by_img, ms = [], [], {}, []
    for info in data["images"]:
        r = ai.suggest(info["file_name"], labels, conf=0.001, max_det=100)
        ms.append(r["ms"])
        for s in r["suggestions"]:
            p = {"image_id": info["id"], "category_id": labels.index(s["class_name"]) + 1,
                 "bbox": s["bbox"], "score": s["score"]}
            box_res.append(p)
            by_img.setdefault(info["id"], []).append(p)
            if cfg["masks"] and s["polygon"] and len(s["polygon"]) >= 6:
                rle = poly_to_rle(s["polygon"], info["height"], info["width"])
                rle["counts"] = rle["counts"].decode()
                seg_res.append({**p, "segmentation": rle})
    with contextlib.redirect_stdout(io.StringIO()):
        out = {"images": len(data["images"]), "objects": len(data["annotations"]), "labels": labels,
               "box": run_coco_eval(gt, box_res, "bbox"),
               "at_conf_0.25": precision_recall(gt, by_img, 0.25),
               # new classes often get lower scores: the Min conf a user would set for this project
               "best_f1_conf": best_f1(gt, by_img),
               "ms_per_image": round(float(np.mean(ms)), 1) if ms else None,
               "classes_known_to_coco_only_detector": sorted(set(cfg["names"]) & COCO_80)}
        if cfg["masks"]:
            out["mask"] = run_coco_eval(gt, seg_res, "segm")

    if cfg["masks"]:  # rough box -> SAM mask, the editor's "box -> mask" tool
        rng = np.random.default_rng(seed)
        ious = []
        for a in data["annotations"][:400]:
            info = data["images"][a["image_id"] - 1]
            gmask = gt.annToMask(a)
            bx, by, bw, bh = a["bbox"]
            if bw < 4 or bh < 4:
                continue
            j = rng.uniform(-0.1, 0.1, 4)
            x0, y0 = bx + j[0] * bw, by + j[1] * bh
            x1, y1 = bx + bw + j[2] * bw, by + bh + j[3] * bh
            r = ai.click_mask(info["file_name"], box=[x0, y0, max(x1 - x0, 2), max(y1 - y0, 2)])
            if r["polygon"]:
                pm = mask_utils.decode(poly_to_rle(r["polygon"], info["height"], info["width"]))
                u = np.logical_or(pm, gmask).sum()
                ious.append(float(np.logical_and(pm, gmask).sum() / u) if u else 0.0)
            else:
                ious.append(0.0)
        out["sam_box_to_mask"] = {"n": len(ious), "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
                                  "share_iou_ge_0.75": round(float(np.mean([v >= 0.75 for v in ious])), 4) if ious else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="images per dataset (val split)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--data", default="eval/data/generalization")
    ap.add_argument("--out", default="eval/results/generalization")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ai = Assistant()
    print("device:", ai.device)
    results = {}
    for name in args.datasets.split(","):
        d = download(name, Path(args.data))
        print(f"== {name}")
        results[name] = evaluate(ai, name, DATASETS[name], d, args.n, args.seed)
        r = results[name]
        print(f"   box AP50 {r['box']['AP50']:.3f}  AP {r['box']['AP']:.3f}"
              + (f"  mask AP {r['mask']['AP']:.3f}" if "mask" in r else "")
              + f"  P/R@0.25 {r['at_conf_0.25']['precision']:.2f}/{r['at_conf_0.25']['recall']:.2f}"
              + f"  best P/R@{r['best_f1_conf']['conf']} {r['best_f1_conf']['precision']:.2f}/{r['best_f1_conf']['recall']:.2f}"
              + (f"  SAM box->mask IoU {r['sam_box_to_mask']['mean_iou']}" if "sam_box_to_mask" in r else ""))
    (out / "generalization.json").write_text(json.dumps(results, indent=2))
    save_run_info(out, "eval_generalization.py", {"datasets": list(results), "images_per_dataset": args.n, "seed": args.seed,
                                                  "split": "val", "yolo_weights": YOLO_WEIGHTS, "sam_weights": SAM_WEIGHTS,
                                                  "labels": "dataset class names, underscores -> spaces",
                                                  "suggest_conf_for_ap": 0.001, "editor_conf": 0.25}, ai.device)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(results)
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.bar(x - 0.2, [results[k]["box"]["AP50"] for k in names], 0.4, label="box AP50", color="#4363d8")
        ax.bar(x + 0.2, [results[k]["at_conf_0.25"]["recall"] for k in names], 0.4, label="recall @ conf 0.25", color="#3cb44b")
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1)
        ax.set_title("Zero-shot pre-labels on domains and classes outside COCO")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "generalization.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
