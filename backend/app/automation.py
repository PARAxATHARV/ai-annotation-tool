"""Automation features built on top of the models: batch pre-labelling, the
uncertainty-sorted review queue, "find similar" across a project, and the
automation dashboard that measures how much of the final labelling the AI did.

All of this is our own logic; ai.py only provides forward passes.
"""
import contextlib
import io
import threading
import time

from sqlmodel import Session, select

from .ai import assistant
from .db import engine
from .models import Annotation, EffortLog, Image, Prediction, Project

# ---------- predictions ----------
def store_predictions(s: Session, image_id: int, suggestions: list[dict], kind: str = "text",
                      replace: bool = True) -> None:
    """Keep the raw AI output. A new text run replaces the image's earlier text run;
    visual ("find similar") results are added on top."""
    if replace:
        for old in s.exec(select(Prediction).where(Prediction.image_id == image_id,
                                                   Prediction.kind == kind)).all():
            s.delete(old)
    for p in suggestions:
        s.add(Prediction(image_id=image_id, class_name=p["class_name"], bbox=p["bbox"],
                         polygon=p.get("polygon"), score=p["score"], kind=kind))


def predictions_by_image(s: Session, pid: int) -> dict[int, list[Prediction]]:
    out: dict[int, list[Prediction]] = {}
    for p in s.exec(select(Prediction).join(Image).where(Image.project_id == pid)).all():
        out.setdefault(p.image_id, []).append(p)
    return out


# ---------- review queue ----------
UNSURE_LOW, UNSURE_HIGH = 0.1, 0.5


def uncertainty(scores: list[float]) -> float:
    """How much an image needs a human, from 0 (AI is confident) to 1.
    Share of the AI's candidate objects that sit in the unsure band (0.1-0.5).
    An image where the AI found nothing at all gets 1: it certainly needs a look."""
    unsure = sum(UNSURE_LOW <= v < UNSURE_HIGH for v in scores)
    sure = sum(v >= UNSURE_HIGH for v in scores)
    if unsure + sure == 0:
        return 1.0
    return round(unsure / (unsure + sure), 3)


def image_order(s: Session, pid: int, order: str = "upload") -> list[int]:
    """Image ids in the order the editor walks through them.
    upload = as uploaded; uncertain = images that are not done, most uncertain first,
    then the done ones."""
    imgs = s.exec(select(Image).where(Image.project_id == pid).order_by(Image.id)).all()
    if order != "uncertain":
        return [i.id for i in imgs]
    preds = predictions_by_image(s, pid)
    def key(i: Image):
        u = uncertainty([p.score for p in preds.get(i.id, [])]) if i.id in preds else 2.0  # never pre-labelled: first
        return (i.status == "done", -u, i.id)
    return [i.id for i in sorted(imgs, key=key)]


# ---------- background jobs (one at a time per project) ----------
JOBS: dict[int, dict] = {}
_jobs_lock = threading.Lock()


def job_status(pid: int) -> dict:
    return JOBS.get(pid, {"running": False})


def _start(pid: int, kind: str, total: int, work) -> dict:
    with _jobs_lock:
        if JOBS.get(pid, {}).get("running"):
            return JOBS[pid]
        job = {"running": True, "kind": kind, "total": total, "done": 0, "found": 0,
               "error": None, "started": time.time(), "seconds": 0.0}
        JOBS[pid] = job

    def run():
        try:
            work(job)
        except Exception as e:  # shown in the UI instead of failing silently
            job["error"] = str(e)
        finally:
            job["running"] = False
            job["seconds"] = round(time.time() - job["started"], 1)

    threading.Thread(target=run, daemon=True).start()
    return job


def start_autolabel(pid: int, only_unlabelled: bool = True) -> dict:
    """Pre-label every image that is not done (and, by default, has no annotations yet)
    with the project's labels. Results are stored as predictions, which the editor shows
    as suggestions to accept or fix."""
    with Session(engine) as s:
        project = s.get(Project, pid)
        imgs = s.exec(select(Image).where(Image.project_id == pid, Image.status != "done")
                      .order_by(Image.id)).all()
        if only_unlabelled:
            labelled = set(s.exec(select(Annotation.image_id).join(Image)
                                  .where(Image.project_id == pid)).all())
            imgs = [i for i in imgs if i.id not in labelled]
        todo = [(i.id, i.path) for i in imgs]
        classes = list(project.classes)
    if not classes:
        return {"running": False, "error": "Add labels to the project first."}

    def work(job):
        for iid, path in todo:
            r = assistant.suggest(path, classes, conf=0.05)
            with Session(engine) as s:
                store_predictions(s, iid, r["suggestions"], "text")
                s.commit()
            job["done"] += 1
            job["found"] += sum(p["score"] >= 0.25 for p in r["suggestions"])

    return _start(pid, "autolabel", len(todo), work)


def start_similar(pid: int, ref_iid: int, box: list[float], class_name: str, conf: float = 0.3) -> dict:
    """Find more objects like one example box in every image of the project that is not done."""
    with Session(engine) as s:
        ref = s.get(Image, ref_iid)
        targets = s.exec(select(Image).where(Image.project_id == pid, Image.status != "done",
                                             Image.id != ref_iid).order_by(Image.id)).all()
        by_path = {i.path: i.id for i in targets}
        ref_path = ref.path

    def work(job):
        for path, sugg, _ms in assistant.similar(ref_path, box, class_name, list(by_path), conf=conf):
            with Session(engine) as s:
                store_predictions(s, by_path[path], sugg, "visual", replace=False)
                s.commit()
            job["done"] += 1
            job["found"] += sum(p["score"] >= 0.25 for p in sugg)

    return _start(pid, "similar", len(by_path), work)


# ---------- automation dashboard ----------
def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(finals: list[Annotation], preds: list[Prediction], thr: float = 0.5):
    """Greedy one-to-one matching, highest score first, same class, box IoU >= thr.
    Returns a list of (final, prediction, iou)."""
    used, pairs = set(), []
    for p in sorted(preds, key=lambda p: -p.score):
        best, best_iou = None, thr
        for k, f in enumerate(finals):
            if k in used or f.class_name != p.class_name:
                continue
            v = box_iou(f.bbox, p.bbox)
            if v >= best_iou:
                best, best_iou = k, v
        if best is not None:
            used.add(best)
            pairs.append((finals[best], p, best_iou))
    return pairs


def coco_ap(images: list[Image], finals: dict, preds: dict) -> dict:
    """Box AP of the AI pre-labels, using the human-approved labels as ground truth."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    names = sorted({a.class_name for lst in finals.values() for a in lst})
    if not names:
        return {}
    cid = {n: k + 1 for k, n in enumerate(names)}
    gt = {"images": [{"id": i.id, "width": i.width, "height": i.height} for i in images],
          "categories": [{"id": v, "name": k} for k, v in cid.items()], "annotations": []}
    for i in images:
        for a in finals.get(i.id, []):
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": i.id,
                                      "category_id": cid[a.class_name], "bbox": a.bbox,
                                      "area": a.bbox[2] * a.bbox[3], "iscrowd": 0})
    dets = [{"image_id": i.id, "category_id": cid[p.class_name], "bbox": p.bbox, "score": p.score}
            for i in images for p in preds.get(i.id, []) if p.class_name in cid]
    if not dets or not gt["annotations"]:
        return {"AP": 0.0, "AP50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = gt
        c.createIndex()
        e = COCOeval(c, c.loadRes(dets), "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    return {"AP": round(float(e.stats[0]), 4), "AP50": round(float(e.stats[1]), 4)}


def automation_report(s: Session, pid: int, conf: float = 0.25) -> dict:
    """How much of the finished labelling the AI did, on the images marked done
    that had AI pre-labels."""
    project = s.get(Project, pid)
    preds_all = predictions_by_image(s, pid)
    done = s.exec(select(Image).where(Image.project_id == pid, Image.status == "done")).all()
    imgs = [i for i in done if i.id in preds_all]
    finals = {i.id: s.exec(select(Annotation).where(Annotation.image_id == i.id)).all() for i in imgs}
    shown = {i: [p for p in preds_all[i] if p.score >= conf] for i in finals}

    n_final = sum(len(v) for v in finals.values())
    n_shown = sum(len(v) for v in shown.values())
    per_class = {c: {"final": 0, "found": 0, "shown": 0, "kept": 0} for c in project.classes}
    found = unchanged = 0
    for iid, fs in finals.items():
        pairs = match(fs, shown[iid])
        found += len(pairs)
        unchanged += sum(1 for f, p, v in pairs if v >= 0.95)
        for f in fs:
            per_class.setdefault(f.class_name, {"final": 0, "found": 0, "shown": 0, "kept": 0})["final"] += 1
        for p in shown[iid]:
            per_class.setdefault(p.class_name, {"final": 0, "found": 0, "shown": 0, "kept": 0})["shown"] += 1
        for f, p, v in pairs:
            per_class[f.class_name]["found"] += 1
            per_class[f.class_name]["kept"] += 1
    for c in per_class.values():
        c["recall"] = round(c["found"] / c["final"], 3) if c["final"] else None
        c["precision"] = round(c["kept"] / c["shown"], 3) if c["shown"] else None

    # time: manual vs assisted, per object, from the effort logs
    effort = {}
    for log, img in s.exec(select(EffortLog, Image).join(Image).where(Image.project_id == pid)).all():
        m = effort.setdefault(log.mode, {"seconds": 0.0, "objects": 0, "images": 0})
        m["seconds"] += log.seconds
        m["images"] += 1
        m["objects"] += len(s.exec(select(Annotation).where(Annotation.image_id == img.id)).all())
    spo = {k: (v["seconds"] / v["objects"] if v["objects"] else None) for k, v in effort.items()}
    speedup = (round(spo["manual"] / spo["assisted"], 2)
               if spo.get("manual") and spo.get("assisted") else None)

    return {
        "images_done_with_ai": len(imgs),
        "images_pre_labelled": len(preds_all),
        "final_objects": n_final,
        "ai_shown": n_shown,
        # share of the final objects the AI had already proposed (IoU >= 0.5, same label)
        "ai_found_share": round(found / n_final, 3) if n_final else None,
        # share of the final objects that are the AI's proposal accepted as is (IoU >= 0.95)
        "accepted_unchanged_share": round(unchanged / n_final, 3) if n_final else None,
        # share of the suggestions shown (conf >= 0.25) that survived review
        "suggestions_kept_share": round(found / n_shown, 3) if n_shown else None,
        "prelabel_box_ap": coco_ap(imgs, finals, preds_all),
        "per_class": per_class,
        "sec_per_object": {k: round(v, 2) for k, v in spo.items() if v is not None},
        "speedup": speedup,
        "conf": conf,
    }
