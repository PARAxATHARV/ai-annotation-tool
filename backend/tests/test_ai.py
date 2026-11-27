"""Runs the real models on a sample photo bundled with Ultralytics (downloads weights once)."""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

import ultralytics  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.ai import mask_to_polygon, polygon_to_bbox  # noqa: E402
from app.main import app  # noqa: E402

BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


def test_geometry():
    import numpy as np
    m = np.zeros((50, 50)); m[10:30, 5:25] = 1
    poly = mask_to_polygon(m)
    assert polygon_to_bbox(poly) == [5.0, 10.0, 19.0, 19.0]


def test_suggest_and_click():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "ai", "classes": ["person", "bus"]}).json()
        with open(BUS, "rb") as f:
            c.post(f"/api/projects/{p['id']}/images", files=[("files", ("bus.jpg", f.read(), "image/jpeg"))])
        iid = c.get(f"/api/projects/{p['id']}/images").json()[0]["id"]
        sug = c.post(f"/api/images/{iid}/suggest").json()["suggestions"]
        names = {s["class_name"] for s in sug}
        assert {"person", "bus"} <= names and all(s["polygon"] for s in sug)
        r = c.post(f"/api/images/{iid}/click", json={"points": [[400, 400]], "labels": [1]}).json()
        assert r["polygon"] and r["bbox"][2] > 50
        # box prompt only: a rough box around the bus gives a tight mask inside it
        r = c.post(f"/api/images/{iid}/click", json={"box": [0, 200, 810, 560]}).json()
        assert r["polygon"] and r["bbox"][2] > 400


def test_new_labels_generalize():
    """Labels that are not COCO classes still get suggestions (open vocabulary)."""
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "novel", "classes": ["sunglasses", "shoe"]}).json()
        with open(BUS, "rb") as f:
            c.post(f"/api/projects/{p['id']}/images", files=[("files", ("bus.jpg", f.read(), "image/jpeg"))])
        iid = c.get(f"/api/projects/{p['id']}/images").json()[0]["id"]
        sug = c.post(f"/api/images/{iid}/suggest", params={"conf": 0.1}).json()["suggestions"]
        assert {"sunglasses", "shoe"} & {s["class_name"] for s in sug}
        assert all(s["class_name"] in ("sunglasses", "shoe") for s in sug)


def test_no_labels_gives_note():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "empty", "classes": []}).json()
        with open(BUS, "rb") as f:
            c.post(f"/api/projects/{p['id']}/images", files=[("files", ("bus.jpg", f.read(), "image/jpeg"))])
        iid = c.get(f"/api/projects/{p['id']}/images").json()[0]["id"]
        r = c.post(f"/api/images/{iid}/suggest").json()
        assert r["suggestions"] == [] and "label" in r["note"]
