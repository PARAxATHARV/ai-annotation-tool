# AI Annotation Tool

A web app for labelling images with **bounding boxes and instance masks**, where two pretrained vision models help while you annotate:

Works for any kind of image and any labels: each project defines its own label list, and nothing is hard-coded.

- **YOLOE-11-seg** (Ultralytics, open-vocabulary) pre-labels each image with boxes and masks **for the labels you typed**. Label names are turned into text embeddings (MobileCLIP), so new classes work without retraining. You accept, fix or reject each suggestion.
- **MobileSAM** turns a click or a rough box into a mask. Extra clicks refine it, right-click or Shift-click marks background, and any box annotation can be turned into a mask with **M**.

Annotations are saved in SQLite and exported as **COCO JSON** and **YOLO** labels (detect and segment), zipped with the images. The app logs time, clicks and edits per image in **manual** and **assisted** mode, so the effort saved can be measured.

## Run it (one command)

Requires Docker Desktop.

```bash
docker compose up --build
```

Then open http://localhost:8080. The first build downloads PyTorch and both model weights, which takes a few minutes. Data (database and uploaded images) is kept in the `appdata` Docker volume.

## How to use

1. Create a project and type your labels in plain words (for example `crack, rust, broken cell`). You can add, rename (updates every annotation), reorder or delete labels on the project page, or add one from the editor's class menu.
2. Upload images or a `.zip` by dragging them in or clicking **choose files**.
3. Click **Start annotating**.
   - **Assisted** mode: AI suggestions for your labels appear as dashed outlines. Use the **Min conf** slider to hide weak ones, **Y** to accept all, or ✓ / ✕ on each.
   - **AI mask** (A): click an object or drag a rough box around it to get a mask, then press **Enter** to add it.
   - **Box → mask** (M or the ⬚→◆ button): turns the selected box into a tight mask.
   - **Box** (B) and **Polygon** (P) draw by hand. **Select** (V) moves shapes, resizes boxes and drags polygon corners.
   - **Manual** mode turns all AI help off. Use it for the baseline effort measurement.
4. Click **Done & next** to save, mark the image done and log the effort.
5. On the project page, click **Export all** or **Export done only**.

Shortcuts: V / B / P / A tools · M box → mask · 1–9 class · Enter finish · Esc cancel · Y accept all · Del delete · ← → previous / next · Cmd+S save.

## Development without Docker

```bash
# backend (Python 3.12)
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision -r requirements.txt
uvicorn app.main:app --reload          # http://localhost:8000/docs

# frontend (Node 20+), in a second terminal
cd frontend
npm install && npm run dev             # http://localhost:5173
```

Run the backend tests with `cd backend && python -m pytest -q`.

## Reproduce the evaluation

Run from the repository root with the backend's Python environment active (`source backend/.venv/bin/activate`).

```bash
# 1. download a fixed 200-image subset of COCO 2017 val (seed 42), with ground truth
python eval/prepare_coco.py --n 200 --seed 42

# 2. model quality with the app's own pipeline: YOLOE-seg prompted with the dataset's class names
#    (box/mask mAP), MobileSAM one-click and rough-box mask IoU
python eval/eval_models.py --data eval/data/coco_val200 --out eval/results

# 3. effort saved: label eval/data/coco_val200/images.zip in a new project, half in Manual and
#    half in Assisted mode, then (N = the project number in the URL, #/p/N)
python eval/eval_effort.py --db backend/data/app.db --project N \
    --gt eval/data/coco_val200/instances.json --out eval/results
```

Results go to `eval/results/`: `model_quality.json` and `.png`, `sam_clicks.csv`, `failures/` (worst click-to-mask cases), `effort_summary.json`, `effort_per_image.csv` and `effort.png`.

## Project structure

```
backend/app/main.py     REST API (FastAPI)
backend/app/ai.py       AI pipeline: device choice, label→embedding cache, mask→polygon→box, SAM embedding cache
backend/app/export.py   COCO and YOLO export
backend/app/models.py   database tables (SQLModel / SQLite)
frontend/src/pages/     React pages; Annotator.tsx is the canvas editor (Konva)
eval/                   evaluation scripts (model quality and effort)
docker-compose.yml      runs backend + frontend (nginx) with one command
```

## References

- Ultralytics (YOLOE), https://github.com/ultralytics/ultralytics (AGPL-3.0)
- YOLOE: Wang et al., "YOLOE: Real-Time Seeing Anything", 2025, https://arxiv.org/abs/2503.07465
- MobileCLIP text encoder: Vasu et al., "MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training", CVPR 2024
- MobileSAM: Zhang et al., "Faster Segment Anything: Towards Lightweight SAM for Mobile Applications", 2023, https://github.com/ChaoningZhang/MobileSAM (Apache-2.0)
- Segment Anything: Kirillov et al., 2023
- COCO dataset: Lin et al., "Microsoft COCO: Common Objects in Context", 2014, https://cocodataset.org
- FastAPI, SQLModel, PyTorch, OpenCV, pycocotools, React, Vite, Konva / react-konva
