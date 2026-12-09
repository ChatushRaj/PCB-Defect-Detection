<div align="center">

# 🔍 PCB Defect Detection with YOLOv5

**Automated visual inspection of printed circuit boards — six manufacturing defect types detected and localised in a single pass.**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](#)
[![YOLOv5](https://img.shields.io/badge/YOLOv5s-Ultralytics-00FFFF)](https://github.com/ultralytics/yolov5)
[![Colab](https://img.shields.io/badge/Trained%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](#)
[![License: All rights reserved](https://img.shields.io/badge/License-All%20rights%20reserved-red.svg)](LICENSE)

</div>

---

## ▶ Walkthrough video (52 s)

[![Inspection app walkthrough: sample boards, confidence threshold, uploading a new board](docs/images/walkthrough-poster.jpg)](docs/walkthrough.mp4)

[Watch the walkthrough](docs/walkthrough.mp4): the inspection app finds shorts and missing holes on validation boards, shows how the confidence threshold changes what is reported, where the model struggles (thin spurs), and grades a newly uploaded board. Recorded from the running app with the included weights.

## Overview

Manual PCB inspection is slow and error-prone, and many defects are only a few pixels wide on a full-board image. This project fine-tunes **YOLOv5s** to detect and localise six common PCB defects, and includes the full pipeline from Pascal-VOC XML annotations to a trained detector.

| Defect | Description |
|---|---|
| `missing_hole` | A drilled hole that is absent |
| `mouse_bite` | Small bite-shaped notches along a copper edge |
| `open_circuit` | A break in a copper trace |
| `short` | Unintended copper bridge between two traces |
| `spur` | A thin copper protrusion from a trace |
| `spurious_copper` | Leftover copper where none should be |

<p align="center">
  <img src="docs/images/defect-gallery.jpg" alt="Close-ups of the six PCB defect types with their annotated bounding boxes" width="820">
  <br><sub>Close-ups of each defect type with its ground-truth bounding box (from the dataset annotations).</sub>
</p>

## Results

Weights in [`weights/best.pt`](weights/best.pt): YOLOv5s (7.0 M parameters, 15.8 GFLOPs) · 416 px input · 50 epochs · batch 16 · trained on a Colab Tesla T4 in 5.5 minutes · validated on 138 images with 580 labelled defects ([per-epoch log](weights/results.csv)).

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|:---:|:---:|:---:|:---:|
| missing_hole | 0.997 | 0.990 | **0.995** | 0.513 |
| short | 0.820 | 0.745 | **0.787** | 0.311 |
| mouse_bite | 0.524 | 0.519 | 0.468 | 0.160 |
| spurious_copper | 0.491 | 0.412 | 0.402 | 0.142 |
| spur | 0.449 | 0.452 | 0.321 | 0.109 |
| open_circuit | 0.407 | 0.516 | 0.311 | 0.116 |
| **All classes** | **0.615** | **0.606** | **0.547** | **0.225** |

An earlier run with the same settings reached mAP@0.5 = 0.575; the difference comes from a different random train/validation split and normal run-to-run variation.

<p align="center">
  <img src="docs/images/predictions-val-batch.jpg" alt="YOLOv5 predictions on 16 validation boards: missing holes and shorts are boxed with confidence scores; most small defects are missed" width="820">
  <br><sub>Predictions of <code>weights/best.pt</code> on validation boards. Missing holes and shorts are found with high confidence; thin defects such as spurs and mouse bites are mostly missed.</sub>
</p>

<details>
<summary>Training curves and confusion matrix</summary>

![Training and validation losses, precision, recall and mAP over 50 epochs](docs/images/training-curves.png)
![Confusion matrix on the validation set](docs/images/confusion-matrix.png)

</details>

<p align="center">
  <img src="docs/images/full-board-annotated.jpg" alt="Full PCB image with three annotated short-circuit defects" width="820">
  <br><sub>A full board with its three annotated <code>short</code> defects: each one covers well under 1% of the image.</sub>
</p>

**Takeaways.** Large, well-defined defects (missing holes, shorts) are detected reliably. The four thin, small defects score much lower: at 416 px a full PCB image is heavily downscaled, so features that are only a few pixels wide largely disappear. Training at a higher resolution or on image tiles is the most promising next step (see [Roadmap](#roadmap)).

## Pipeline

```mermaid
flowchart LR
    A[PCB images +<br/>Pascal-VOC XML] --> B[XmlToTxt<br/>XML → YOLO txt]
    B --> C[Train / val split<br/>YOLOv5 folder layout]
    C --> D[Fine-tune YOLOv5s<br/>COCO-pretrained]
    D --> E[Validate<br/>P · R · mAP]
    D --> F[Detect on<br/>new boards]
```

1. **Annotation conversion** — [`XmlToTxt-master/`](XmlToTxt-master) converts Pascal-VOC bounding boxes into normalised YOLO format using the class list in `classes.txt`.
2. **Dataset layout** — [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) writes a seeded, class-stratified split into `images/{train,val}` and `labels/{train,val}` — also runnable as [`notebooks/01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb).
3. **Training & evaluation** — [`notebooks/02_training_yolov5_colab.ipynb`](notebooks/02_training_yolov5_colab.ipynb) runs on a fresh Colab GPU runtime: clones this repo, builds the dataset, trains from `yolov5s.pt`, validates and runs detection (no Google Drive setup needed).

## Inspection app

A small web app turns the detector into a tool: upload a board photo (or pick one of six validation boards), and every defect is boxed on the image, counted per class and listed with its confidence. Hovering a detection highlights its box, and a slider sets the confidence threshold.

<p align="center"><img src="docs/images/inspection-app.png" alt="Inspection app showing five shorts boxed on a circuit board, with per-class counts and a detection list" width="860"></p>

```bash
git clone https://github.com/ChatushRaj/PCB-Defect-Detection.git
cd PCB-Defect-Detection
git clone https://github.com/ultralytics/yolov5            # YOLOv5 code (ignored by git)
pip install -r yolov5/requirements.txt -r app/requirements.txt
python app/server.py                                        # → http://localhost:8000
```

It runs on CPU (about 0.1–0.3 s per board). The API is plain JSON: `POST /api/detect` with an `image` file returns the boxes, classes and confidences; `GET /api/info` describes the model. Set `YOLOV5_DIR` or `PCB_WEIGHTS` to use other locations.

## Getting started

> **Trained weights are included:** [`weights/best.pt`](weights/best.pt) (14 MB). To run detection straight away, clone the repo, install YOLOv5 (step 2 below) and use `--weights ../weights/best.pt`.
>
> To retrain, [open the training notebook in Colab](https://colab.research.google.com/github/ChatushRaj/PCB-Defect-Detection/blob/main/notebooks/02_training_yolov5_colab.ipynb), choose a T4 GPU runtime and **Runtime → Run all** (about 6 minutes of training), or use the commands below.


```bash
git clone https://github.com/ChatushRaj/PCB-Defect-Detection.git
cd PCB-Defect-Detection

# 1. Build the YOLO dataset: converts XML → YOLO labels and makes a
#    reproducible, class-stratified 80/20 split into dataset-pcb/
python scripts/prepare_dataset.py

# 2. Train with YOLOv5
git clone https://github.com/ultralytics/yolov5.git
cd yolov5 && pip install -r requirements.txt
python train.py --img 416 --batch 16 --epochs 50 \
                --data ../notebooks/dataset.yaml --weights yolov5s.pt --cache --name pcb

# 3. Evaluate and detect
python val.py    --weights runs/train/pcb/weights/best.pt --data ../notebooks/dataset.yaml
python detect.py --weights runs/train/pcb/weights/best.pt --source path/to/pcb_image.jpg

# Or skip training and use the included weights
python detect.py --weights ../weights/best.pt --img 416 --source path/to/pcb_image.jpg
```

> The standalone converter in [`XmlToTxt-master/`](XmlToTxt-master) produces identical labels if you prefer it:
> `python xmltotxt.py -c classes.txt -xml ../PCB_DATASET/Annotations -out out`

## Dataset

[PCB Defects dataset](https://www.kaggle.com/datasets/akhatova/pcb-defects) (originally released by the Open Lab on Human-Robot Interaction, Peking University): **693 images** of 10 base boards with synthetically introduced defects and **2,953 annotated defects** across the six classes (~115 images per class).

```
PCB_DATASET/
├── Annotations/<class>/*.xml   Pascal-VOC bounding boxes
├── images/<class>/*.jpg        Defective boards
└── PCB_USED/                   The 10 defect-free reference boards
```

## Project structure

```
PCB-Defect-Detection/
├── notebooks/
│   ├── 01_data_preparation.ipynb       Builds dataset-pcb/ and checks the split (runs from a fresh clone)
│   ├── 02_training_yolov5_colab.ipynb  Training, validation and detection on Colab (with the original run's output)
│   └── dataset.yaml                    YOLOv5 dataset config (6 classes)
├── app/
│   ├── server.py                       Flask API + inspection UI (python app/server.py)
│   ├── static/index.html               Single-page inspection app
│   └── samples/                        Six validation boards to try
├── weights/best.pt                     Trained YOLOv5s weights (+ per-epoch results.csv)
├── scripts/prepare_dataset.py          XML → YOLO conversion + reproducible train/val split
├── XmlToTxt-master/                    Pascal-VOC → YOLO converter
├── PCB_DATASET/                        Images and annotations
├── requirements.txt
└── LICENSE
```

## Roadmap

- [ ] Train at higher resolution (640–1024 px) or on tiled crops to recover small defects
- [ ] Compare with YOLOv8 / YOLO11
- [x] Serve the model through a web API and inspection app (`app/`)
- [ ] Export to ONNX / TensorRT for edge inspection hardware

## Acknowledgements

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) (the inspection app loads it from a local clone)
- [XmlToTxt](https://github.com/isabek/XmlToTxt) by Isabek Tashiev — annotation converter
- PCB defect dataset — Open Lab on Human-Robot Interaction, Peking University

## License

Copyright © 2026 Chatush Raj Thotamsetty. **All rights reserved.**

This code is published for viewing and evaluation only. Third-party parts keep their own terms: the [XmlToTxt](https://github.com/isabek/XmlToTxt) converter in `XmlToTxt-master/` belongs to its author, and the PCB dataset in `PCB_DATASET/` belongs to the Open Lab on Human-Robot Interaction, Peking University. It may not be copied, reused, modified or redistributed, in whole or in part, without written permission. See [LICENSE](LICENSE) for the full terms.
