"""Download a reproducible subset of COCO 2017 val: images + instance annotations (boxes and masks).

    python eval/prepare_coco.py --n 200 --seed 42

Writes eval/data/coco_val200/
    images/            the selected images
    instances.json     COCO ground truth for just those images (all 80 categories)
    images.zip         the same images zipped, ready to upload into the app
"""
import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/data/coco_val200")
    args = ap.parse_args()
    out = Path(args.out)
    raw = Path("eval/data/raw")

    ann_json = raw / "instances_val2017.json"
    if not ann_json.exists():
        zip_path = raw / "annotations_trainval2017.zip"
        if not zip_path.exists():
            print("Downloading COCO annotations (about 250 MB, once)...")
            download(ANN_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            ann_json.write_bytes(z.read("annotations/instances_val2017.json"))
    coco = json.loads(ann_json.read_text())

    # only images with at least one normal (non-crowd) object
    has_obj = {a["image_id"] for a in coco["annotations"] if not a["iscrowd"]}
    ids = sorted(has_obj)
    chosen = set(random.Random(args.seed).sample(ids, args.n))
    images = [im for im in coco["images"] if im["id"] in chosen]
    anns = [a for a in coco["annotations"] if a["image_id"] in chosen]
    subset = {"info": {"description": f"COCO 2017 val, {args.n} images, seed {args.seed}"},
              "images": images, "annotations": anns, "categories": coco["categories"]}

    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for k, im in enumerate(images, 1):
        dest = img_dir / im["file_name"]
        if not dest.exists():
            download(IMG_URL.format(im["file_name"]), dest)
        print(f"\rimages {k}/{len(images)}", end="", flush=True)
    print()
    (out / "instances.json").write_text(json.dumps(subset))
    with zipfile.ZipFile(out / "images.zip", "w") as z:
        for im in images:
            z.write(img_dir / im["file_name"], im["file_name"])
    print(f"{len(images)} images, {len(anns)} objects -> {out}")


if __name__ == "__main__":
    main()
