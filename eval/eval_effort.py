"""Effort saved by AI assistance, and the quality of the labels you produced, read from the app's database.

How to collect the data: in a NEW project, label one block of images in Manual mode and another
block in Assisted mode (alternate blocks of 10 so practice doesn't favour one mode), always finishing
an image with "Done & next". Then:

    python eval/eval_effort.py --db backend/data/app.db --project 2 \
        --gt eval/data/coco_val200/instances.json --out eval/results

(With Docker, copy the database out first:  docker compose cp backend:/data/app.db eval/data/app.db)
"""
import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_info import save_run_info

PLAN_PREFIX = re.compile(r"^\d+_(manual|assisted)_")  # added by make_effort_split.py


def coco_name(filename: str) -> str:
    return PLAN_PREFIX.sub("", Path(filename).name)


def load(db_path, project_id):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    images = {r["id"]: dict(r) for r in con.execute("SELECT * FROM image WHERE project_id = ?", (project_id,))}
    row = con.execute("SELECT classes FROM project WHERE id = ?", (project_id,)).fetchone()
    classes = json.loads(row["classes"]) if row and row["classes"] else []
    anns = defaultdict(list)
    for r in con.execute("SELECT a.* FROM annotation a JOIN image i ON a.image_id = i.id WHERE i.project_id = ?", (project_id,)):
        d = dict(r)
        d["bbox"] = json.loads(d["bbox"])
        d["polygon"] = json.loads(d["polygon"]) if d["polygon"] else None
        anns[d["image_id"]].append(d)
    logs = defaultdict(list)
    for r in con.execute("SELECT e.* FROM effortlog e JOIN image i ON e.image_id = i.id WHERE i.project_id = ? ORDER BY e.id", (project_id,)):
        logs[r["image_id"]].append(dict(r))
    return images, anns, logs, classes


def label_quality(gt_path, images, anns, img_ids, classes):
    """Score the saved labels of the given images against COCO ground truth (box and mask AP),
    only for the project's labels (objects of other COCO classes were never meant to be labelled)."""
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(gt_path)
    by_name = {im["file_name"]: im for im in gt.dataset["images"]}
    cat = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    box_res, seg_res, gt_ids = [], [], []
    for iid in img_ids:
        g = by_name.get(coco_name(images[iid]["filename"]))
        if not g:
            continue
        gt_ids.append(g["id"])
        for a in anns[iid]:
            if a["class_name"] not in cat:
                continue
            p = {"image_id": g["id"], "category_id": cat[a["class_name"]], "bbox": a["bbox"], "score": 1.0}
            box_res.append(p)
            if a["polygon"] and len(a["polygon"]) >= 6:
                rle = mask_utils.merge(mask_utils.frPyObjects([a["polygon"]], g["height"], g["width"]))
                rle["counts"] = rle["counts"].decode()
                seg_res.append({**p, "segmentation": rle})
    cat_ids = [cat[c] for c in classes if c in cat]
    out = {"images_matched": len(gt_ids), "classes_scored": [c for c in classes if c in cat]}
    for kind, res in (("bbox", box_res), ("segm", seg_res)):
        if not res or not gt_ids:
            out[kind] = None
            continue
        ev = COCOeval(gt, gt.loadRes(res), kind)
        ev.params.imgIds = gt_ids
        if cat_ids:
            ev.params.catIds = cat_ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        out[kind] = {"AP": round(float(ev.stats[0]), 4), "AP50": round(float(ev.stats[1]), 4), "AR100": round(float(ev.stats[8]), 4)}
    return out


def paired(rows, plan_path):
    """Compare each manual image with its matched assisted image (same number of target objects).
    Reports the per-pair seconds per object, how many pairs assisted won, and an exact two-sided
    sign test (no extra packages)."""
    from math import comb
    plan = {r["file"].split("_", 2)[2]: r for r in csv.DictReader(open(plan_path))}
    by_pair = defaultdict(dict)
    for r in rows:
        pr = plan.get(r["filename"])
        if pr and r["objects"]:
            by_pair[int(pr["pair_id"])][r["mode"]] = r["seconds"] / r["objects"]
    pairs = []
    for pid, d in sorted(by_pair.items()):
        if "manual" in d and "assisted" in d:
            pairs.append({"pair_id": pid, "manual_sec_per_object": round(d["manual"], 2),
                          "assisted_sec_per_object": round(d["assisted"], 2),
                          "ratio": round(d["manual"] / d["assisted"], 2) if d["assisted"] else None})
    n = len(pairs)
    diffs = [p["manual_sec_per_object"] - p["assisted_sec_per_object"] for p in pairs]  # > 0: assisted faster
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    m = wins + losses  # the sign test uses only the non-tied pairs
    k = min(wins, losses)
    p_sign = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else None
    # effect size: matched-pairs rank-biserial r (Wilcoxon ranks of |difference|, ties averaged),
    # +1 = assisted faster in every pair, -1 = manual faster in every pair
    nz = sorted((abs(d), d) for d in diffs if d != 0)
    ranks, i = [0.0] * len(nz), 0
    while i < len(nz):
        j = i
        while j + 1 < len(nz) and nz[j + 1][0] == nz[i][0]:
            j += 1
        ranks[i:j + 1] = [(i + j) / 2 + 1] * (j - i + 1)
        i = j + 1
    pos = sum(r for r, (_, d) in zip(ranks, nz) if d > 0)
    neg = sum(r for r, (_, d) in zip(ranks, nz) if d < 0)
    r_rb = (pos - neg) / (pos + neg) if nz else None
    ratios = [p["ratio"] for p in pairs if p["ratio"]]
    return {"pairs": pairs, "n_pairs": n, "n_non_tied": m, "ties": n - m,
            "assisted_faster_in": wins, "manual_faster_in": losses,
            "sign_test_p_two_sided": round(p_sign, 4) if p_sign is not None else None,
            "effect_size": {
                "median_saved_sec_per_object": round(float(np.median(diffs)), 2) if diffs else None,
                "mean_saved_sec_per_object": round(float(np.mean(diffs)), 2) if diffs else None,
                "median_speedup_x": round(float(np.median(ratios)), 2) if ratios else None,
                "geometric_mean_speedup_x": round(float(np.exp(np.mean(np.log(ratios)))), 2) if ratios else None,
                "rank_biserial_r": round(r_rb, 3) if r_rb is not None else None}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="backend/data/app.db")
    ap.add_argument("--project", type=int, required=True, help="project id (the number in the app URL #/p/N)")
    ap.add_argument("--gt", default=None, help="COCO ground truth json, to score your labels")
    ap.add_argument("--plan", default=None, help="plan.csv from make_effort_split.py, for the matched-pair comparison")
    ap.add_argument("--out", default="eval/results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images, anns, logs, classes = load(args.db, args.project)
    rows = []
    for iid, ls in logs.items():
        mode = ls[0]["mode"]  # an image counts for the mode it was first labelled in
        rows.append({
            "image_id": iid, "filename": coco_name(images[iid]["filename"]), "mode": mode,
            "objects": len(anns[iid]),
            "seconds": round(sum(l["seconds"] for l in ls), 2),
            "clicks": sum(l["clicks"] for l in ls), "keys": sum(l["keys"] for l in ls),
            "edits": sum(l["edits"] for l in ls), "accepted": sum(l["accepted"] for l in ls),
            "rejected": sum(l["rejected"] for l in ls),
            "from_yolo": sum(a["source"] == "yolo" for a in anns[iid]),
            "from_sam": sum(a["source"] == "sam" for a in anns[iid]),
            "manual_shapes": sum(a["source"] == "manual" for a in anns[iid]),
        })
    if not rows:
        raise SystemExit("No effort logs for this project. Finish images with 'Done & next' first.")

    with open(out / "effort_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for mode in ("manual", "assisted"):
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        objs = sum(r["objects"] for r in rs)
        secs = np.array([r["seconds"] for r in rs])
        summary[mode] = {
            "images": len(rs), "objects": objs,
            "sec_per_image": round(float(secs.mean()), 2),
            "sec_per_object": round(float(secs.sum() / max(objs, 1)), 2),
            "clicks_per_object": round(sum(r["clicks"] for r in rs) / max(objs, 1), 2),
            "edits_per_object": round(sum(r["edits"] for r in rs) / max(objs, 1), 2),
            "suggestions_accepted": sum(r["accepted"] for r in rs),
            "suggestions_rejected": sum(r["rejected"] for r in rs),
            "objects_from_yolo": sum(r["from_yolo"] for r in rs),
            "objects_from_sam": sum(r["from_sam"] for r in rs),
            "objects_drawn_by_hand": sum(r["manual_shapes"] for r in rs),
        }
        if args.gt:
            summary[mode]["label_quality"] = label_quality(args.gt, images, anns, [r["image_id"] for r in rs], classes)

    if "manual" in summary and "assisted" in summary:
        m, a = summary["manual"], summary["assisted"]
        summary["comparison"] = {
            "time_saved_per_object_pct": round(100 * (1 - a["sec_per_object"] / m["sec_per_object"]), 1) if m["sec_per_object"] else None,
            "speedup_x": round(m["sec_per_object"] / a["sec_per_object"], 2) if a["sec_per_object"] else None,
            "clicks_saved_per_object_pct": round(100 * (1 - a["clicks_per_object"] / m["clicks_per_object"]), 1) if m["clicks_per_object"] else None,
        }
    if args.plan:
        summary["matched_pairs"] = paired(rows, args.plan)
    summary["notes"] = {"timing": "active seconds while the tab is visible, including waiting for AI responses",
                        "study": "single-user pilot study"}
    (out / "effort_summary.json").write_text(json.dumps(summary, indent=2))
    save_run_info(out, "eval_effort.py", {"db": args.db, "project": args.project, "labels": classes,
                                          "images_per_mode": {k: summary[k]["images"] for k in ("manual", "assisted") if k in summary},
                                          "gt": args.gt, "annotator": "single user (pilot study)"})
    print(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        modes = [k for k in ("manual", "assisted") if k in summary]
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
        colors = ["#9aa3ae", "#2563eb"][: len(modes)]
        ax[0].bar(modes, [summary[k]["sec_per_object"] for k in modes], color=colors)
        ax[0].set(title="Seconds per object", ylabel="s")
        ax[1].bar(modes, [summary[k]["clicks_per_object"] for k in modes], color=colors)
        ax[1].set(title="Clicks per object")
        for axis in ax:
            for p in axis.patches:
                axis.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "effort.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
