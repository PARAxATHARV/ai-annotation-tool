import io
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage
from pydantic import BaseModel
from sqlmodel import Session, select

from .ai import assistant, clean_labels
from .db import IMAGES_DIR, get_session, init_db
from .export import build_export
from .models import Annotation, AnnotationIn, EffortLog, Image, Project, ProjectCreate

ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="AI Annotation Tool", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------- projects ----------
@app.post("/api/projects")
def create_project(body: ProjectCreate, s: Session = Depends(get_session)):
    p = Project(name=body.name.strip() or "Untitled", classes=clean_labels(body.classes))
    s.add(p)
    s.commit()
    s.refresh(p)
    return p


@app.get("/api/projects")
def list_projects(s: Session = Depends(get_session)):
    return s.exec(select(Project)).all()


@app.get("/api/projects/{pid}")
def get_project(pid: int, s: Session = Depends(get_session)):
    p = s.get(Project, pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


@app.patch("/api/projects/{pid}")
def update_project(pid: int, body: ProjectCreate, s: Session = Depends(get_session)):
    p = get_project(pid, s)
    p.name, p.classes = body.name.strip() or p.name, clean_labels(body.classes)
    s.add(p)
    s.commit()
    s.refresh(p)
    return p


# ---------- labels (user-defined per project, nothing hard-coded) ----------
class LabelRename(BaseModel):
    old: str
    new: str


class LabelDelete(BaseModel):
    name: str


def _project_annotations(s: Session, pid: int):
    return s.exec(select(Annotation).join(Image).where(Image.project_id == pid)).all()


@app.get("/api/projects/{pid}/labels")
def label_counts(pid: int, s: Session = Depends(get_session)):
    """Each label with how many annotations use it. Names used in annotations but
    missing from the label list are reported too, so nothing gets lost."""
    p = get_project(pid, s)
    counts = {c: 0 for c in p.classes}
    for a in _project_annotations(s, pid):
        counts[a.class_name] = counts.get(a.class_name, 0) + 1
    return [{"name": k, "count": v, "in_project": k in p.classes} for k, v in counts.items()]


@app.post("/api/projects/{pid}/labels/rename")
def rename_label(pid: int, body: LabelRename, s: Session = Depends(get_session)):
    """Rename a label everywhere. Renaming onto an existing label merges the two."""
    p = get_project(pid, s)
    new = body.new.strip()
    if not new:
        raise HTTPException(400, "new name is empty")
    classes = [new if c == body.old else c for c in p.classes]
    if body.old not in p.classes:
        classes.append(new)
    p.classes = clean_labels(classes)
    s.add(p)
    n = 0
    for a in _project_annotations(s, pid):
        if a.class_name == body.old:
            a.class_name = new
            s.add(a)
            n += 1
    s.commit()
    s.refresh(p)
    return {"project": p, "annotations_updated": n}


@app.post("/api/projects/{pid}/labels/delete")
def delete_label(pid: int, body: LabelDelete, s: Session = Depends(get_session)):
    """Remove a label from the project and delete the annotations that use it."""
    p = get_project(pid, s)
    p.classes = [c for c in p.classes if c != body.name]
    s.add(p)
    n = 0
    for a in _project_annotations(s, pid):
        if a.class_name == body.name:
            s.delete(a)
            n += 1
    s.commit()
    s.refresh(p)
    return {"project": p, "annotations_deleted": n}


# ---------- images ----------
def _save_image(s: Session, pid: int, name: str, data: bytes) -> Image | None:
    if Path(name).suffix.lower() not in ALLOWED:
        return None
    try:
        im = PILImage.open(io.BytesIO(data))
        im.verify()
        im = PILImage.open(io.BytesIO(data))
    except Exception:
        return None
    folder = IMAGES_DIR / str(pid)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
    dest.write_bytes(data)
    img = Image(project_id=pid, filename=Path(name).name, path=str(dest),
                width=im.width, height=im.height)
    s.add(img)
    return img


@app.post("/api/projects/{pid}/images")
async def upload_images(pid: int, files: list[UploadFile], s: Session = Depends(get_session)):
    get_project(pid, s)
    added = []
    for f in files:
        data = await f.read()
        if f.filename.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    if not info.is_dir() and not info.filename.startswith("__MACOSX"):
                        img = _save_image(s, pid, info.filename, z.read(info))
                        if img:
                            added.append(img)
        else:
            img = _save_image(s, pid, f.filename, data)
            if img:
                added.append(img)
    s.commit()
    return {"added": len(added)}


@app.get("/api/projects/{pid}/images")
def list_images(pid: int, s: Session = Depends(get_session)):
    imgs = s.exec(select(Image).where(Image.project_id == pid).order_by(Image.id)).all()
    counts = {}
    for a in s.exec(select(Annotation).join(Image).where(Image.project_id == pid)).all():
        counts[a.image_id] = counts.get(a.image_id, 0) + 1
    return [{**i.model_dump(exclude={"path"}), "n_annotations": counts.get(i.id, 0)} for i in imgs]


def _get_image(iid: int, s: Session) -> Image:
    img = s.get(Image, iid)
    if not img:
        raise HTTPException(404, "image not found")
    return img


@app.get("/api/images/{iid}")
def get_image(iid: int, s: Session = Depends(get_session)):
    img = _get_image(iid, s)
    ids = s.exec(select(Image.id).where(Image.project_id == img.project_id).order_by(Image.id)).all()
    k = ids.index(iid)
    return {**img.model_dump(exclude={"path"}),
            "prev_id": ids[k - 1] if k > 0 else None,
            "next_id": ids[k + 1] if k + 1 < len(ids) else None,
            "index": k, "total": len(ids)}


@app.get("/api/images/{iid}/file")
def image_file(iid: int, s: Session = Depends(get_session)):
    return FileResponse(_get_image(iid, s).path)


# ---------- annotations ----------
@app.get("/api/images/{iid}/annotations")
def get_annotations(iid: int, s: Session = Depends(get_session)):
    return s.exec(select(Annotation).where(Annotation.image_id == iid)).all()


@app.put("/api/images/{iid}/annotations")
def save_annotations(iid: int, items: list[AnnotationIn], done: bool = False,
                     s: Session = Depends(get_session)):
    """Replace all annotations of an image with the list sent by the editor."""
    img = _get_image(iid, s)
    for old in s.exec(select(Annotation).where(Annotation.image_id == iid)).all():
        s.delete(old)
    for a in items:
        s.add(Annotation(image_id=iid, **a.model_dump()))
    if done:
        img.status = "done"
        s.add(img)
    s.commit()
    return {"saved": len(items)}


# ---------- AI assistance ----------
class ClickBody(BaseModel):
    points: list[list[float]] = []   # [[x, y], ...] in image pixels
    labels: list[int] = []           # 1 = object, 0 = background
    box: list[float] | None = None   # optional rough box [x, y, w, h] in image pixels


@app.get("/api/models/status")
def models_status():
    return assistant.status()


@app.post("/api/images/{iid}/suggest")
def suggest(iid: int, conf: float = 0.25, s: Session = Depends(get_session)):
    img = _get_image(iid, s)
    project = s.get(Project, img.project_id)
    return assistant.suggest(img.path, project.classes, conf=conf)


@app.post("/api/images/{iid}/click")
def click(iid: int, body: ClickBody, s: Session = Depends(get_session)):
    if len(body.points) != len(body.labels):
        raise HTTPException(400, "points and labels must be the same length")
    if not body.points and not body.box:
        raise HTTPException(400, "send at least one point or a box")
    if body.box and (len(body.box) != 4 or body.box[2] <= 1 or body.box[3] <= 1):
        raise HTTPException(400, "box must be [x, y, w, h] with a positive size")
    return assistant.click_mask(_get_image(iid, s).path, body.points, body.labels, body.box)


# ---------- export ----------
@app.get("/api/projects/{pid}/export")
def export(pid: int, only_done: bool = False, s: Session = Depends(get_session)):
    p = get_project(pid, s)
    data = build_export(s, p, only_done=only_done)
    name = "".join(ch if ch.isalnum() else "_" for ch in p.name) or "project"
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}_export.zip"'})


# ---------- effort logging ----------
class EffortIn(BaseModel):
    mode: str  # manual | assisted
    seconds: float
    clicks: int = 0
    keys: int = 0
    edits: int = 0
    accepted: int = 0
    rejected: int = 0


@app.post("/api/images/{iid}/effort")
def log_effort(iid: int, body: EffortIn, s: Session = Depends(get_session)):
    _get_image(iid, s)
    if body.mode not in ("manual", "assisted"):
        raise HTTPException(400, "mode must be manual or assisted")
    s.add(EffortLog(image_id=iid, **body.model_dump()))
    s.commit()
    return {"ok": True}


@app.get("/api/projects/{pid}/effort")
def effort_summary(pid: int, s: Session = Depends(get_session)):
    """Per-mode averages: seconds, clicks and edits per image and per object."""
    rows = s.exec(select(EffortLog, Image).join(Image).where(Image.project_id == pid)).all()
    out = {}
    for log, img in rows:
        n_obj = len(s.exec(select(Annotation).where(Annotation.image_id == img.id)).all())
        m = out.setdefault(log.mode, {"images": 0, "objects": 0, "seconds": 0.0,
                                      "clicks": 0, "keys": 0, "edits": 0,
                                      "accepted": 0, "rejected": 0})
        m["images"] += 1
        m["objects"] += n_obj
        for k in ("seconds", "clicks", "keys", "edits", "accepted", "rejected"):
            m[k] += getattr(log, k)
    for m in out.values():
        n, o = m["images"], max(m["objects"], 1)
        m["sec_per_image"] = round(m["seconds"] / n, 2)
        m["sec_per_object"] = round(m["seconds"] / o, 2)
        m["clicks_per_object"] = round(m["clicks"] / o, 2)
    return out


@app.get("/api/projects/{pid}/effort/logs")
def effort_logs(pid: int, s: Session = Depends(get_session)):
    rows = s.exec(select(EffortLog).join(Image).where(Image.project_id == pid)).all()
    return rows
