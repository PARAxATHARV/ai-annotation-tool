import io
import json
import os
import tempfile
import zipfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402


def png():
    b = io.BytesIO()
    Image.new("RGB", (100, 50), "blue").save(b, "PNG")
    return b.getvalue()


def test_export_and_effort():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "exp", "classes": ["cat"]}).json()
        c.post(f"/api/projects/{p['id']}/images", files=[("files", ("x.png", png(), "image/png"))])
        iid = c.get(f"/api/projects/{p['id']}/images").json()[0]["id"]
        c.put(f"/api/images/{iid}/annotations?done=true", json=[
            {"class_name": "cat", "bbox": [10, 10, 20, 10], "polygon": [10, 10, 30, 10, 30, 20, 10, 20]},
            {"class_name": "dog", "bbox": [50, 20, 10, 10]}])
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{p['id']}/export").content))
        coco = json.loads(z.read("coco/annotations.json"))
        assert [cat["name"] for cat in coco["categories"]] == ["cat", "dog"]
        assert coco["annotations"][0]["area"] == 200
        stem = f"{iid}_x"
        det = z.read(f"yolo/labels/detect/{stem}.txt").decode().splitlines()
        assert det[0] == "0 0.200000 0.300000 0.200000 0.200000"
        assert len(z.read(f"yolo/labels/segment/{stem}.txt").decode().splitlines()[1].split()) == 9
        assert f"images/{stem}.png" in z.namelist()
        import xml.etree.ElementTree as ET
        voc = ET.fromstring(z.read(f"voc/Annotations/{stem}.xml"))
        assert [o.find("name").text for o in voc.iter("object")] == ["cat", "dog"]
        bb = voc.find("object/bndbox")
        assert [int(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")] == [11, 11, 30, 20]

        c.post(f"/api/images/{iid}/effort", json={"mode": "assisted", "seconds": 12, "clicks": 6})
        summ = c.get(f"/api/projects/{p['id']}/effort").json()
        assert summ["assisted"]["sec_per_object"] == 6.0
