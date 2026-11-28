"""Export a project's annotations with its images, in two standard formats.

- COCO JSON (boxes + polygon masks), the format most training code and pycocotools read.
- YOLO txt: labels/detect (class cx cy w h) and labels/segment (class x1 y1 x2 y2 ...),
  all normalised to 0..1, plus a data.yaml listing the classes.
- Pascal VOC XML: one file per image with pixel boxes (VOC has no polygons).
"""
import io
import json
import zipfile
from xml.sax.saxutils import escape
from datetime import datetime, timezone
from pathlib import Path

from sqlmodel import Session, select

from .models import Annotation, Image, Project


def _polygon_area(poly: list[float]) -> float:
    xs, ys = poly[0::2], poly[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2


def voc_xml(fname: str, img: Image, anns: list[Annotation]) -> str:
    objs = []
    for a in anns:
        x, y, w, h = a.bbox
        x0, y0 = max(1, round(x) + 1), max(1, round(y) + 1)  # VOC is 1-based
        x1, y1 = min(img.width, round(x + w)), min(img.height, round(y + h))
        objs.append(f"""  <object>
    <name>{escape(a.class_name)}</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox>
  </object>""")
    body = "\n".join(objs)
    return f"""<annotation>
  <folder>images</folder>
  <filename>{escape(fname)}</filename>
  <size><width>{img.width}</width><height>{img.height}</height><depth>3</depth></size>
  <segmented>0</segmented>
{body}
</annotation>
"""


def build_export(s: Session, project: Project, only_done: bool = False) -> bytes:
    images = s.exec(select(Image).where(Image.project_id == project.id).order_by(Image.id)).all()
    if only_done:
        images = [i for i in images if i.status == "done"]
    anns = {i.id: s.exec(select(Annotation).where(Annotation.image_id == i.id)).all() for i in images}

    # class list: project labels first, then any extra names that appear in annotations
    classes = list(project.classes)
    for lst in anns.values():
        for a in lst:
            if a.class_name not in classes:
                classes.append(a.class_name)
    cid = {c: k for k, c in enumerate(classes)}

    coco = {
        "info": {"description": f"{project.name}, exported by AI Annotation Tool",
                 "date_created": datetime.now(timezone.utc).isoformat()},
        "images": [], "annotations": [],
        "categories": [{"id": k + 1, "name": c, "supercategory": "object"} for k, c in enumerate(classes)],
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        ann_id = 1
        for img in images:
            # unique file name inside the zip: {image id}_{original name}
            fname = f"{img.id}_{Path(img.filename).name}"
            z.write(img.path, f"images/{fname}")
            coco["images"].append({"id": img.id, "file_name": fname,
                                   "width": img.width, "height": img.height})
            det_lines, seg_lines = [], []
            for a in anns[img.id]:
                x, y, w, h = a.bbox
                entry = {"id": ann_id, "image_id": img.id, "category_id": cid[a.class_name] + 1,
                         "bbox": [x, y, w, h], "iscrowd": 0,
                         "area": _polygon_area(a.polygon) if a.polygon else w * h,
                         "segmentation": [a.polygon] if a.polygon else []}
                coco["annotations"].append(entry)
                ann_id += 1
                k = cid[a.class_name]
                W, H = img.width, img.height
                det_lines.append(f"{k} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
                poly = a.polygon or [x, y, x + w, y, x + w, y + h, x, y + h]
                pts = " ".join(f"{v / (W if i % 2 == 0 else H):.6f}" for i, v in enumerate(poly))
                seg_lines.append(f"{k} {pts}")
            stem = Path(fname).stem
            z.writestr(f"yolo/labels/detect/{stem}.txt", "\n".join(det_lines))
            z.writestr(f"yolo/labels/segment/{stem}.txt", "\n".join(seg_lines))
            z.writestr(f"voc/Annotations/{stem}.xml", voc_xml(fname, img, anns[img.id]))
        z.writestr("coco/annotations.json", json.dumps(coco))
        names = "\n".join(f"  {k}: {c}" for k, c in enumerate(classes))
        z.writestr("yolo/data.yaml", f"path: .\ntrain: ../images\nval: ../images\nnames:\n{names}\n")
        z.writestr("README.txt",
                   "images/                 the annotated images\n"
                   "coco/annotations.json   COCO format (boxes + polygon masks)\n"
                   "yolo/labels/detect/     YOLO boxes: class cx cy w h (normalised)\n"
                   "yolo/labels/segment/    YOLO masks: class x1 y1 x2 y2 ... (normalised)\n"
                   "yolo/data.yaml          class names\n"
                   "voc/Annotations/        Pascal VOC XML, one file per image (boxes only)\n")
    return buf.getvalue()
