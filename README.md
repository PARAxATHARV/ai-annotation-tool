# AI Annotation Tool

A general-purpose web app for labelling images with **bounding boxes and instance masks**. It works for any kind of image and any labels: each project defines its own label list, and nothing is hard-coded. Two pretrained vision models help while you annotate:

- **YOLOE-11-seg** (Ultralytics, open-vocabulary) pre-labels each image with boxes and masks **for the labels you typed**. Label names are turned into text embeddings (MobileCLIP), so new classes work without retraining. You accept, fix or reject each suggestion.
- **MobileSAM** turns a click or a rough box into a mask. Extra clicks refine it, right-click or Shift-click marks background, and any box annotation can be turned into a mask with **M**.

Automation on top of the models:

- **Pre-label all images** in one click (background job with progress). Pre-labels open in the editor as suggestions.
- **Review queue**: images sorted by how unsure the AI is, so human time goes where it is needed.
- **Find similar**: select one object and the AI finds more like it (visual prompt), in the same image or in every image of the project. Useful for things that are hard to name.
- **Automation dashboard**: on finished images, how many final objects the AI had already proposed, how many were accepted unchanged, the pre-labels' box AP against your final labels, and the speed-up per object versus manual labelling.

Annotations are saved in SQLite and exported as **COCO JSON**, **YOLO** labels (detect and segment) and **Pascal VOC** XML, zipped with the images. The app logs time, clicks and edits per image in **manual** and **assisted** mode, so the effort saved can be measured.

## Run it (one command)

Requires Docker Desktop.

```bash
docker compose up --build
```

Then open http://localhost:8080. The first build downloads PyTorch and the model weights (YOLOE, its MobileCLIP text encoder and MobileSAM, about 700 MB), which takes several minutes. Data (database and uploaded images) is kept in the `appdata` Docker volume.

## How to use

1. Create a project and type your labels in plain words (for example `crack, rust, broken cell`). You can add, rename (updates every annotation), reorder or delete labels on the project page, or add one from the editor's class menu.
2. Upload images or a `.zip` by dragging them in or clicking **choose files**.
3. Optional: click **Pre-label all images with AI**, and set **Order** to **Review queue** to work on the most uncertain images first.
4. Click **Start annotating**.
   - **Assisted** mode: AI suggestions for your labels appear as dashed outlines. Use the **Min conf** slider to hide weak ones, **Y** to accept all, or ✓ / ✕ on each.
   - **AI mask** (A): click an object or drag a rough box around it to get a mask, then press **Enter** to add it.
   - **Box → mask** (M or the ⬚→◆ button): turns the selected box into a tight mask.
   - **Find similar** (F, or Shift+F for all images): uses the selected object as an example.
   - **Box** (B) and **Polygon** (P) draw by hand. **Select** (V) moves shapes, resizes boxes and drags polygon corners.
   - **Manual** mode turns all AI help off. Use it for the baseline effort measurement.
5. Click **Done & next** to save, mark the image done and log the effort.
6. On the project page, see the **Automation** and **Effort** panels, and click **Export all** or **Export done only**.

Shortcuts: V / B / P / A tools · M box → mask · F / Shift+F find similar · 1–9 class · Enter finish · Esc cancel · Y accept all · Del delete · ← → previous / next · Cmd+S save.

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

# 3. effort saved: pick 20 images, matched by difficulty and randomly split into Manual / Assisted
python eval/make_effort_split.py --n 20 --seed 42      # writes eval/data/effort/images and PLAN.md
#    label them in a new project following PLAN.md, then (N = the project number in the URL, #/p/N)
python eval/eval_effort.py --db backend/data/app.db --project N \
    --gt eval/data/coco_val200/instances.json --out eval/results

# 4. generalization: zero-shot pre-labels on domains and classes outside COCO
#    (cracks, car parts, African wildlife, pills; downloaded automatically)
python eval/eval_generalization.py --n 100 --out eval/results/generalization

# 5. detector comparison on the same data: YOLOE vs YOLO-World vs Grounding DINO vs OWLv2
pip install transformers   # only for Grounding DINO and OWLv2
python eval/eval_detectors.py --n 50 --out eval/results/detectors
```

Results go to `eval/results/`: `model_quality.json` and `.png`, `sam_clicks.csv`, `failures/` (worst click-to-mask cases), `effort_summary.json`, `effort_per_image.csv`, `effort.png`, `generalization/` and `detectors/`. Every script also writes `run_info.json` (commit, device, versions, seed, image count, thresholds) so each number can be traced to its settings.

## Project structure

```
backend/app/main.py     REST API (FastAPI)
backend/app/ai.py       AI pipeline: device choice, label→embedding cache, visual prompts, mask→polygon→box, SAM embedding cache
backend/app/automation.py  batch pre-labelling jobs, review-queue uncertainty, find similar, automation dashboard
backend/app/export.py   COCO, YOLO and Pascal VOC export
backend/app/models.py   database tables (SQLModel / SQLite)
frontend/src/pages/     React pages; Annotator.tsx is the canvas editor (Konva)
eval/                   evaluation scripts (model quality, effort, generalization, detector comparison)
docker-compose.yml      runs backend + frontend (nginx) with one command
```

## References

- Ultralytics (YOLOE), https://github.com/ultralytics/ultralytics (AGPL-3.0)
- YOLOE: Wang et al., "YOLOE: Real-Time Seeing Anything", 2025, https://arxiv.org/abs/2503.07465
- MobileCLIP text encoder: Vasu et al., "MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training", CVPR 2024
- MobileSAM: Zhang et al., "Faster Segment Anything: Towards Lightweight SAM for Mobile Applications", 2023, https://github.com/ChaoningZhang/MobileSAM (Apache-2.0)
- Segment Anything: Kirillov et al., 2023
- Grounding DINO: Liu et al., "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection", ECCV 2024 (comparison only)
- OWLv2: Minderer et al., "Scaling Open-Vocabulary Object Detection", NeurIPS 2023 (comparison only)
- YOLO-World: Cheng et al., "YOLO-World: Real-Time Open-Vocabulary Object Detection", CVPR 2024 (comparison only)
- Ultralytics public datasets used for the generalization test: crack-seg, carparts-seg, african-wildlife, medical-pills
- COCO dataset: Lin et al., "Microsoft COCO: Common Objects in Context", 2014, https://cocodataset.org
- FastAPI, SQLModel, PyTorch, OpenCV, pycocotools, React, Vite, Konva / react-konva
