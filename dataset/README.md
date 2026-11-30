# Annotated dataset

`effort_study/` is the dataset labelled with this tool during the effort study (Section 3.3 of the report), exported with **Export all**:

- 20 images from COCO val2017, each labelled once (10 in Manual mode, 10 in Assisted mode; the mode is in the file name)
- 57 objects, labels: person, car, chair, cup, bottle, dog
- `coco/annotations.json`: COCO format (boxes + polygon masks)
- `yolo/labels/detect/` and `yolo/labels/segment/`: YOLO boxes and masks, `yolo/data.yaml` with class names
- `voc/Annotations/`: Pascal VOC XML (boxes)

Download everything as a zip: https://github.com/PARAxATHARV/ai-annotation-tool/archive/refs/heads/main.zip (the dataset is in `dataset/effort_study/`).

The images come from the COCO dataset (Lin et al., 2014) and keep their original Flickr licences; see https://cocodataset.org/#termsofuse. The annotations were made by me with this tool.
