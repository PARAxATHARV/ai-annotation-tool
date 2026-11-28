"""Batch pre-labelling, review queue, find similar and the automation dashboard,
with the real models on the Ultralytics sample photos."""
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

import ultralytics  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.automation import uncertainty  # noqa: E402
from app.main import app  # noqa: E402

ASSETS = Path(ultralytics.__file__).parent / "assets"


def test_uncertainty_rule():
    assert uncertainty([]) == 1.0                 # AI found nothing: needs a human
    assert uncertainty([0.9, 0.8]) == 0.0         # all confident
    assert uncertainty([0.9, 0.3]) == 0.5
    assert uncertainty([0.05]) == 1.0             # below the unsure band counts as nothing


def wait(c, pid):
    for _ in range(300):
        j = c.get(f"/api/projects/{pid}/job").json()
        if not j["running"]:
            return j
        time.sleep(0.2)
    raise TimeoutError


def test_autolabel_queue_similar_dashboard():
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"name": "auto", "classes": ["person", "bus"]}).json()
        pid = p["id"]
        for name in ("bus.jpg", "zidane.jpg"):
            c.post(f"/api/projects/{pid}/images", files=[("files", (name, (ASSETS / name).read_bytes(), "image/jpeg"))])
        imgs = c.get(f"/api/projects/{pid}/images").json()
        bus, zid = imgs[0]["id"], imgs[1]["id"]

        # 1. batch pre-labelling
        assert c.post(f"/api/projects/{pid}/autolabel").json()["total"] == 2
        j = wait(c, pid)
        assert j["error"] is None and j["done"] == 2 and j["found"] >= 4
        imgs = c.get(f"/api/projects/{pid}/images").json()
        assert all(i["uncertainty"] is not None and i["n_suggestions"] > 0 for i in imgs)
        preds = c.get(f"/api/images/{bus}/predictions").json()
        assert {"person", "bus"} <= {x["class_name"] for x in preds}

        # 2. review queue order follows uncertainty
        u = {i["id"]: i["uncertainty"] for i in imgs}
        first = max(u, key=lambda k: (u[k], -k))
        info = c.get(f"/api/images/{first}", params={"order": "uncertain"}).json()
        assert info["index"] == 0

        # 3. find similar: one person on bus.jpg as the example
        # the largest person as the example (a fully visible one works best)
        person = max((x for x in preds if x["class_name"] == "person" and x["score"] > 0.5),
                     key=lambda x: x["bbox"][2] * x["bbox"][3])
        r = c.post(f"/api/images/{bus}/similar", json={"box": person["bbox"], "class_name": "person"}).json()
        assert len(r["suggestions"]) >= 2 and all(x["class_name"] == "person" for x in r["suggestions"])
        start = c.post(f"/api/images/{bus}/similar",
                       json={"box": person["bbox"], "class_name": "person", "scope": "project"}).json()
        assert start["total"] == 1
        assert wait(c, pid)["found"] >= 1
        assert any(x["kind"] == "visual" for x in c.get(f"/api/images/{zid}/predictions").json())
        # text prompting still works after visual prompting
        sug = c.post(f"/api/images/{bus}/suggest").json()["suggestions"]
        assert {"person", "bus"} <= {x["class_name"] for x in sug}

        # 4. accept the confident text pre-labels on bus.jpg, fix one, mark done -> dashboard
        text = [x for x in c.get(f"/api/images/{bus}/predictions").json() if x["kind"] == "text" and x["score"] >= 0.25]
        final = [{k: x[k] for k in ("class_name", "bbox", "polygon", "source", "score")} for x in text]
        final[0]["bbox"] = [v + 15 for v in final[0]["bbox"][:2]] + final[0]["bbox"][2:]  # an edit
        final.append({"class_name": "person", "bbox": [1, 1, 30, 60], "source": "manual"})  # one the AI missed
        c.put(f"/api/images/{bus}/annotations?done=true", json=final)
        c.post(f"/api/images/{bus}/effort", json={"mode": "assisted", "seconds": 20})
        rep = c.get(f"/api/projects/{pid}/automation").json()
        n = len(final)
        assert rep["images_done_with_ai"] == 1 and rep["final_objects"] == n
        assert rep["ai_found_share"] == round((n - 1) / n, 3)
        assert rep["accepted_unchanged_share"] < rep["ai_found_share"]
        assert 0 < rep["prelabel_box_ap"]["AP50"] <= 1
        assert rep["per_class"]["person"]["final"] >= 2
