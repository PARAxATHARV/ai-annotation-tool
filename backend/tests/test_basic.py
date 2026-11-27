import io
import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402


def make_png(w=64, h=48):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "red").save(buf, "PNG")
    return buf.getvalue()


def test_project_upload_annotate():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "demo", "classes": ["cat", "dog"]}).json()
        r = c.post(f"/api/projects/{p['id']}/images",
                   files=[("files", ("a.png", make_png(), "image/png"))])
        assert r.json()["added"] == 1
        img = c.get(f"/api/projects/{p['id']}/images").json()[0]
        assert (img["width"], img["height"]) == (64, 48)
        ann = [{"class_name": "cat", "bbox": [1, 2, 10, 10],
                "polygon": [1, 2, 11, 2, 11, 12, 1, 12]}]
        c.put(f"/api/images/{img['id']}/annotations?done=true", json=ann)
        got = c.get(f"/api/images/{img['id']}/annotations").json()
        assert got[0]["class_name"] == "cat" and len(got[0]["polygon"]) == 8
        assert c.get(f"/api/images/{img['id']}").json()["status"] == "done"


def test_labels_rename_merge_delete():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "lbl", "classes": [" Crack ", "crack", "rust", ""]}).json()
        assert p["classes"] == ["Crack", "rust"]  # cleaned: stripped, deduped, empties dropped
        c.post(f"/api/projects/{p['id']}/images", files=[("files", ("a.png", make_png(), "image/png"))])
        iid = c.get(f"/api/projects/{p['id']}/images").json()[0]["id"]
        box = [1, 2, 10, 10]
        c.put(f"/api/images/{iid}/annotations", json=[
            {"class_name": "Crack", "bbox": box}, {"class_name": "rust", "bbox": box},
            {"class_name": "rust", "bbox": box}])
        r = c.post(f"/api/projects/{p['id']}/labels/rename", json={"old": "Crack", "new": "hairline crack"}).json()
        assert r["annotations_updated"] == 1 and r["project"]["classes"] == ["hairline crack", "rust"]
        # rename onto an existing label merges
        r = c.post(f"/api/projects/{p['id']}/labels/rename", json={"old": "rust", "new": "hairline crack"}).json()
        assert r["project"]["classes"] == ["hairline crack"]
        counts = {x["name"]: x["count"] for x in c.get(f"/api/projects/{p['id']}/labels").json()}
        assert counts == {"hairline crack": 3}
        r = c.post(f"/api/projects/{p['id']}/labels/delete", json={"name": "hairline crack"}).json()
        assert r["annotations_deleted"] == 3 and r["project"]["classes"] == []
