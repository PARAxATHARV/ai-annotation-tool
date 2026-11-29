"""Model quality on the COCO subset, using the app's own AI pipeline (backend/app/ai.py).

1. YOLOE-seg suggestions, prompted with the dataset's own class names (read from the
   annotation file, exactly like a user typing labels into a project): box mAP and
   mask mAP (pycocotools), plus precision / recall at the editor's default confidence (0.25).
2. MobileSAM click-to-mask: one click at the most interior point of every ground-truth
   object, then mask IoU and box IoU against the truth, split by object size.
3. MobileSAM box-to-mask: a rough box (the true box with each side moved by up to 10%,
   like a quick human drag) -> mask IoU against the true mask.

    python eval/eval_models.py --data eval/data/coco_val200 --out eval/results
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("WEIGHTS_DIR", str(BACKEND / "weights"))  # reuse the weights the app downloaded
from app.ai import SAM_WEIGHTS, YOLO_WEIGHTS, Assistant  # noqa: E402
from run_info import save_run_info  # noqa: E402

STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def poly_to_rle(poly, h, w):
    return mask_utils.merge(mask_utils.frPyObjects([poly], h, w))


def box_iou(a, b):
    ax1, ay1, bx1, by1 = a[0], a[1], b[0], b[1]
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def size_bucket(area):
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def run_coco_eval(gt, results, iou_type):
    if not results:
        return {k: 0.0 for k in STAT_NAMES}
    dt = gt.loadRes(results)
    ev = COCOeval(gt, dt, iou_type)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {k: round(float(v), 4) for k, v in zip(STAT_NAMES, ev.stats)}


def precision_recall(gt, preds_by_img, conf, iou_thr=0.5):
    """Greedy same-class box matching at one confidence: what the editor user actually sees."""
    tp = fp = n_gt = 0
    for img_id in gt.getImgIds():
        g = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=img_id, iscrowd=False))]
        n_gt += len(g)
        used = set()
        for p in sorted([p for p in preds_by_img.get(img_id, []) if p["score"] >= conf], key=lambda p: -p["score"]):
            best, best_j = 0.0, None
            for j, a in enumerate(g):
                if j in used or a["category_id"] != p["category_id"]:
                    continue
                iou = box_iou(p["bbox"], a["bbox"])
                if iou > best:
                    best, best_j = iou, j
            if best >= iou_thr:
                tp += 1
                used.add(best_j)
            else:
                fp += 1
    return {"conf": conf, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(n_gt, 1), 4), "tp": tp, "fp": fp, "gt": n_gt}


def interior_point(mask):
    """The pixel farthest from the object's border: a click a person would plausibly make."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return float(x), float(y)


def draw_failure(path, img_path, gt_mask, pred_poly, click, title):
    im = cv2.imread(str(img_path))
    cnts, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cnts, -1, (0, 200, 0), 2)
    if pred_poly:
        pts = np.array(pred_poly, dtype=np.int32).reshape(-1, 2)
        cv2.polylines(im, [pts], True, (0, 0, 255), 2)
    cv2.circle(im, (int(click[0]), int(click[1])), 6, (255, 255, 0), -1)
    cv2.putText(im, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(path), im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/data/coco_val200")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--max-objects", type=int, default=1500, help="cap on SAM click evaluations")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "failures").mkdir(exist_ok=True)

    gt = COCO(str(data / "instances.json"))
    name_to_cat = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    cat_name = {v: k for k, v in name_to_cat.items()}
    labels = list(name_to_cat)  # the dataset's classes, not anything hard-coded in the app
    ai = Assistant()
    print("device:", ai.device, "| labels:", len(labels))
    rng = np.random.default_rng(0)

    # ---------- 1. YOLOE-seg suggestions ----------
    box_res, seg_res, preds_by_img, yolo_ms = [], [], {}, []
    img_ids = gt.getImgIds()
    for k, img_id in enumerate(img_ids, 1):
        info = gt.loadImgs(img_id)[0]
        r = ai.suggest(str(data / "images" / info["file_name"]), labels, conf=0.001, max_det=100)
        yolo_ms.append(r["ms"])
        for s in r["suggestions"]:
            cat = name_to_cat.get(s["class_name"])
            if cat is None:
                continue
            p = {"image_id": img_id, "category_id": cat, "bbox": s["bbox"], "score": s["score"]}
            box_res.append(p)
            preds_by_img.setdefault(img_id, []).append(p)
            if s["polygon"] and len(s["polygon"]) >= 6:
                rle = poly_to_rle(s["polygon"], info["height"], info["width"])
                rle["counts"] = rle["counts"].decode()
                seg_res.append({**p, "segmentation": rle})
        print(f"\rYOLO {k}/{len(img_ids)}", end="", flush=True)
    print()
    yolo = {"box": run_coco_eval(gt, box_res, "bbox"), "mask": run_coco_eval(gt, seg_res, "segm"),
            "at_editor_default": precision_recall(gt, preds_by_img, 0.25),
            "pr_curve": [precision_recall(gt, preds_by_img, c) for c in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)],
            "ms_per_image": round(float(np.mean(yolo_ms)), 1)}

    # ---------- 2. MobileSAM click-to-mask ----------
    rows = []
    anns = [a for a in gt.loadAnns(gt.getAnnIds(iscrowd=False)) if a["area"] >= 64]
    anns.sort(key=lambda a: (a["image_id"], a["id"]))
    anns = anns[: args.max_objects]
    t0 = time.time()
    for k, a in enumerate(anns, 1):
        info = gt.loadImgs(a["image_id"])[0]
        path = data / "images" / info["file_name"]
        gmask = gt.annToMask(a)
        x, y = interior_point(gmask)
        r = ai.click_mask(str(path), [[x, y]], [1])
        if r["polygon"]:
            pmask = mask_utils.decode(poly_to_rle(r["polygon"], info["height"], info["width"]))
            inter = np.logical_and(pmask, gmask).sum()
            union = np.logical_or(pmask, gmask).sum()
            m_iou = float(inter / union) if union else 0.0
            b_iou = box_iou(r["bbox"], a["bbox"])
        else:
            m_iou = b_iou = 0.0
        # rough box prompt: true box, each side moved by up to 10% of the box size
        bx, by, bw, bh = a["bbox"]
        j = rng.uniform(-0.1, 0.1, 4)
        x0, y0 = bx + j[0] * bw, by + j[1] * bh
        x1, y1 = bx + bw + j[2] * bw, by + bh + j[3] * bh
        rb = ai.click_mask(str(path), box=[x0, y0, max(x1 - x0, 2), max(y1 - y0, 2)])
        if rb["polygon"]:
            pmask = mask_utils.decode(poly_to_rle(rb["polygon"], info["height"], info["width"]))
            union = np.logical_or(pmask, gmask).sum()
            box_m_iou = float(np.logical_and(pmask, gmask).sum() / union) if union else 0.0
        else:
            box_m_iou = 0.0
        rows.append({"image_id": a["image_id"], "ann_id": a["id"], "category": cat_name[a["category_id"]],
                     "area": round(a["area"]), "size": size_bucket(a["area"]), "click_x": round(x), "click_y": round(y),
                     "mask_iou": round(m_iou, 4), "box_iou": round(b_iou, 4), "ms": r["ms"],
                     "boxprompt_mask_iou": round(box_m_iou, 4),
                     "_poly": r["polygon"]})
        print(f"\rSAM {k}/{len(anns)}", end="", flush=True)
    print(f"  ({time.time() - t0:.0f}s)")

    def summarize(rs):
        if not rs:
            return {"n": 0}
        mi = np.array([r["mask_iou"] for r in rs])
        bi = np.array([r["box_iou"] for r in rs])
        return {"n": len(rs), "mean_mask_iou": round(float(mi.mean()), 4), "median_mask_iou": round(float(np.median(mi)), 4),
                "mean_box_iou": round(float(bi.mean()), 4), "share_mask_iou_ge_0.75": round(float((mi >= 0.75).mean()), 4),
                "share_box_iou_ge_0.5": round(float((bi >= 0.5).mean()), 4),
                "boxprompt_mean_mask_iou": round(float(np.mean([r["boxprompt_mask_iou"] for r in rs])), 4),
                "boxprompt_share_mask_iou_ge_0.75": round(float(np.mean([r["boxprompt_mask_iou"] >= 0.75 for r in rs])), 4)}

    sam = {"all": summarize(rows), **{s: summarize([r for r in rows if r["size"] == s]) for s in ("small", "medium", "large")},
           "ms_per_click": round(float(np.mean([r["ms"] for r in rows])), 1) if rows else None}

    with open(out / "sam_clicks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if not k.startswith("_")] if rows else ["n"])
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if not k.startswith("_")})

    # failure cases: the worst medium/large objects (small ones fail for obvious reasons)
    worst = sorted([r for r in rows if r["size"] != "small"], key=lambda r: r["mask_iou"])[:8]
    for i, r in enumerate(worst):
        info = gt.loadImgs(r["image_id"])[0]
        gmask = gt.annToMask(gt.loadAnns(r["ann_id"])[0])
        draw_failure(out / "failures" / f"sam_{i}_{r['category'].replace(' ', '_')}.jpg", data / "images" / info["file_name"],
                     gmask, r["_poly"], (r["click_x"], r["click_y"]), f"{r['category']} IoU {r['mask_iou']:.2f}")

    summary = {"dataset": str(data), "images": len(img_ids), "device": ai.device, "labels": labels,
               "yoloe_seg_prompted": yolo, "mobilesam_one_click_and_box": sam}
    (out / "model_quality.json").write_text(json.dumps(summary, indent=2))
    save_run_info(out, "eval_models.py", {"dataset": str(data), "images": len(img_ids), "labels": "dataset's own class names",
                                          "yolo_weights": YOLO_WEIGHTS, "sam_weights": SAM_WEIGHTS,
                                          "suggest_conf_for_ap": 0.001, "editor_conf": 0.25, "match_iou": 0.5,
                                          "sam_objects": len(rows), "box_prompt_jitter": "±10% per side, seed 0"},
                  ai.device)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].hist([[r["mask_iou"] for r in rows], [r["boxprompt_mask_iou"] for r in rows]], bins=20, range=(0, 1),
                   color=["#4363d8", "#3cb44b"], label=["one click", "rough box"])
        ax[0].legend()
        ax[0].set(title="MobileSAM prompts", xlabel="mask IoU with ground truth", ylabel="objects")
        pr = yolo["pr_curve"]
        ax[1].plot([p["recall"] for p in pr], [p["precision"] for p in pr], "o-", color="#e6194b")
        for p in pr:
            ax[1].annotate(f"{p['conf']}", (p["recall"], p["precision"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax[1].set(title="YOLOE-seg suggestions (box IoU 0.5)", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(out / "model_quality.png", dpi=150)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)

    print(json.dumps({"yolo_box_AP": yolo["box"]["AP"], "yolo_box_AP50": yolo["box"]["AP50"],
                      "yolo_mask_AP": yolo["mask"]["AP"], "at_conf_0.25": yolo["at_editor_default"],
                      "sam_click_mean_mask_iou": sam["all"].get("mean_mask_iou"),
                      "sam_box_mean_mask_iou": sam["all"].get("boxprompt_mean_mask_iou")}, indent=2))


if __name__ == "__main__":
    main()
