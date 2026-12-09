"""PCB defect inspection web app.

Serves a single-page UI and a JSON API around the YOLOv5s weights in weights/best.pt.

    python app/server.py            # then open http://localhost:8000

The YOLOv5 code is loaded from a local clone (see README, "Run the inspection app").
"""
import io
import os
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
YOLOV5_DIR = Path(os.environ.get("YOLOV5_DIR", ROOT / "yolov5"))
WEIGHTS = Path(os.environ.get("PCB_WEIGHTS", ROOT / "weights" / "best.pt"))
SAMPLES_DIR = APP_DIR / "samples"
IMG_SIZE = 416
MAX_BYTES = 15 * 1024 * 1024

DEFECTS = {
    "missing_hole": "Missing hole",
    "mouse_bite": "Mouse bite",
    "open_circuit": "Open circuit",
    "short": "Short",
    "spur": "Spur",
    "spurious_copper": "Spurious copper",
}

if not YOLOV5_DIR.is_dir():
    raise SystemExit(f"YOLOv5 code not found at {YOLOV5_DIR}. Run: git clone https://github.com/ultralytics/yolov5 "
                     f"&& pip install -r yolov5/requirements.txt  (or set YOLOV5_DIR).")
if not WEIGHTS.is_file():
    raise SystemExit(f"Weights not found at {WEIGHTS}.")

model = torch.hub.load(str(YOLOV5_DIR), "custom", path=str(WEIGHTS), source="local", device="cpu", _verbose=False)
model.conf = 0.05  # return low-confidence boxes too; the UI filters with its slider
model.iou = 0.45
print(f"Loaded {WEIGHTS.name}: classes {list(model.names.values())}")

app = Flask(__name__, static_folder=str(APP_DIR / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES


def detect(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    t0 = time.perf_counter()
    results = model(image, size=IMG_SIZE)
    ms = (time.perf_counter() - t0) * 1000
    boxes = []
    for x1, y1, x2, y2, conf, cls in results.xyxy[0].tolist():
        key = model.names[int(cls)]
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": conf,
                      "class": key, "label": DEFECTS.get(key, key)})
    boxes.sort(key=lambda b: -b["confidence"])
    return {"width": image.width, "height": image.height, "inference_ms": round(ms, 1), "detections": boxes}


@app.get("/")
def index():
    return send_from_directory(APP_DIR / "static", "index.html")


@app.post("/api/detect")
def api_detect():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="Attach a PCB image in the 'image' field."), 400
    try:
        image = Image.open(io.BytesIO(file.read()))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file is not a readable image."), 400
    return jsonify(detect(image))


@app.get("/api/samples")
def samples():
    files = sorted(p.name for p in SAMPLES_DIR.glob("*.jpg"))
    return jsonify(samples=[{"name": f, "url": f"/samples/{f}",
                             "defect": DEFECTS.get("_".join(f.split("_")[1:-1]), "")} for f in files])


@app.get("/samples/<path:name>")
def sample_file(name):
    return send_from_directory(SAMPLES_DIR, name)


@app.get("/api/detect-sample/<path:name>")
def detect_sample(name):
    path = (SAMPLES_DIR / name).resolve()
    if path.parent != SAMPLES_DIR.resolve() or not path.is_file():
        return jsonify(error="Sample not found."), 404
    return jsonify(detect(Image.open(path)))


@app.get("/api/info")
def info():
    return jsonify(model="YOLOv5s", weights=WEIGHTS.name, input_size=IMG_SIZE, classes=DEFECTS,
                   map50=0.547, map50_95=0.225, validation_images=138)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 15 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
