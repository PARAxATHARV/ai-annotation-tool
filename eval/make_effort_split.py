"""Prepare a fair manual-vs-assisted effort study from the COCO subset.

Picks images that contain the target classes with a manageable number of objects,
pairs images of similar difficulty (same number of target objects), and randomly sends
one image of each pair to Manual and the other to Assisted, so both modes get the same
workload. The order alternates in blocks (M, A, M, A) so practice does not favour one mode.

    python eval/make_effort_split.py --n 20 --seed 42

Writes eval/data/effort/
    images/       NN_manual_<coco name>.jpg / NN_assisted_<coco name>.jpg, in labelling order
    plan.csv      the order, the mode for each image and its number of target objects
    PLAN.md       what to type as labels and how to run the study
eval_effort.py strips the NN_mode_ prefix when it matches images to the COCO ground truth.
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

DEFAULT_CLASSES = "person,car,chair,cup,bottle,dog"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/data/coco_val200")
    ap.add_argument("--classes", default=DEFAULT_CLASSES, help="labels for the study, comma separated")
    ap.add_argument("--n", type=int, default=20, help="images in total (even number)")
    ap.add_argument("--min-objects", type=int, default=2)
    ap.add_argument("--max-objects", type=int, default=8)
    ap.add_argument("--block", type=int, default=5, help="images per block before switching mode")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/data/effort")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    coco = json.loads((data / "instances.json").read_text())
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    missing = [c for c in classes if c not in cat.values()]
    if missing:
        raise SystemExit(f"not COCO classes: {missing}")

    # target objects per image (no crowd regions, ignore tiny objects nobody would label)
    count = Counter()
    for a in coco["annotations"]:
        if not a["iscrowd"] and cat[a["category_id"]] in classes and a["area"] >= 32 * 32:
            count[a["image_id"]] += 1
    pool = sorted(i for i, k in count.items() if args.min_objects <= k <= args.max_objects)
    if len(pool) < args.n:
        raise SystemExit(f"only {len(pool)} suitable images; widen --min/--max-objects or --classes")

    rng = random.Random(args.seed)
    chosen = rng.sample(pool, args.n)
    # pair images of similar difficulty, then flip a coin inside each pair
    chosen.sort(key=lambda i: (count[i], i))
    manual, assisted, pair_of = [], [], {}
    for k, (a, b) in enumerate(zip(chosen[0::2], chosen[1::2]), 1):
        if rng.random() < 0.5:
            a, b = b, a
        manual.append(a)
        assisted.append(b)
        pair_of[a] = pair_of[b] = k
    rng.shuffle(manual)
    rng.shuffle(assisted)

    # labelling order: blocks of M and A alternating
    order = []
    m, a = list(manual), list(assisted)
    while m or a:
        order += [("manual", i) for i in m[: args.block]]
        m = m[args.block:]
        order += [("assisted", i) for i in a[: args.block]]
        a = a[args.block:]

    names = {im["id"]: im["file_name"] for im in coco["images"]}
    img_out = out / "images"
    if img_out.exists():
        shutil.rmtree(img_out)
    img_out.mkdir(parents=True)
    rows = []
    for k, (mode, iid) in enumerate(order, 1):
        new = f"{k:02d}_{mode}_{names[iid]}"
        shutil.copy(data / "images" / names[iid], img_out / new)
        rows.append({"order": k, "file": new, "mode": mode, "pair_id": pair_of[iid],
                     "target_objects": count[iid], "coco_image_id": iid})
    with open(out / "plan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    obj = {md: sum(r["target_objects"] for r in rows if r["mode"] == md) for md in ("manual", "assisted")}
    lines = [f"| {r['order']} | {r['file']} | **{r['mode']}** | {r['pair_id']} | {r['target_objects']} |" for r in rows]
    (out / "PLAN.md").write_text(f"""# Effort study plan (seed {args.seed})

Labels to type when creating the project (exactly this, in this order):

    {", ".join(classes)}

Target objects: manual {obj['manual']}, assisted {obj['assisted']} (pairs matched by object count).

1. Create a new project "Effort study" with the labels above.
2. Upload all {len(rows)} files from `{img_out}` (they sort in labelling order).
3. Open image 01 and work through the list below in order. Before each image, set the mode
   shown (Manual / Assisted button in the editor). In Assisted mode keep Min conf at 0.25.
   Do not use "Pre-label all images" in this project: its time would not be counted, which
   would make Assisted look faster than it is. Assisted images ask the AI when you open them.
4. Label every visible object of the labels above (ignore tiny ones), boxes or masks to the same
   standard in both modes, then press **Done & next**. Do not leave an image half done.
5. Afterwards: `python eval/eval_effort.py --project <N> --gt {data / 'instances.json'} --plan {out / 'plan.csv'}`

Timing note: the editor's timer counts active time while the tab is visible, including the wait
for AI suggestions and masks, so Assisted times include model latency.

| # | file | mode | pair | target objects |
|---|---|---|---|---|
""" + "\n".join(lines) + "\n")
    print(f"{len(rows)} images -> {img_out}  (manual {obj['manual']} objects, assisted {obj['assisted']} objects)")
    print(f"plan: {out / 'PLAN.md'}")


if __name__ == "__main__":
    main()
