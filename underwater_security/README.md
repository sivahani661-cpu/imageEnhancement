# Underwater Naval Security — Image Enhancement & Detection System

A full OpenCV-based pipeline for enhancing underwater imagery and detecting
naval threats (divers, mines, foreign objects, unauthorized vessels).

---

## Project Structure

```
underwater_security/
├── enhance/
│   ├── color_correction.py   # Red boost, gray-world white balance, histogram stretch
│   ├── clahe.py              # CLAHE contrast, gamma correction, unsharp masking
│   └── dehazing.py           # Bilateral/NLM noise reduction, Dark Channel Prior dehazing
├── detect/
│   ├── motion_detector.py    # MOG2 background subtraction, optical flow, HOG diver shape
│   ├── blob_detector.py      # Blob detector, contour analysis, Hough circles (mines)
│   └── yolo_detector.py      # YOLOv4 / ONNX deep learning detector via cv2.dnn
├── classify/
│   └── threat_classifier.py  # Rule-based threat level classifier, CSRT tracker, alert system
├── utils/
│   └── video_io.py           # Video I/O helpers, frame saving, alert logging
├── main.py                   # Full pipeline runner (CLI)
├── requirements.txt
└── output/                   # Generated outputs (created at runtime)
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Basic — camera or video file
```bash
python main.py --source 0                    # webcam
python main.py --source underwater.mp4       # video file
python main.py --source rtsp://192.168.1.10/stream   # ROV/IP camera
```

### With YOLO detection
```bash
# Download YOLOv4 weights first:
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
wget https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg

python main.py --source underwater.mp4 --yolo-weights yolov4.weights --yolo-cfg yolov4.cfg
```

### With restricted security zone
```bash
# Mark pixels (x1 y1 x2 y2) as restricted — threats inside get CRITICAL level
python main.py --source 0 --zone 100 100 900 600
```

### Side-by-side comparison (original vs enhanced)
```bash
python main.py --source underwater.mp4 --compare
```

### Full options
```bash
python main.py \
  --source underwater.mp4 \
  --output output/ \
  --yolo-weights yolov4.weights \
  --yolo-cfg yolov4.cfg \
  --depth 1.6 \
  --zone 50 50 1200 700 \
  --compare \
  --save-frames
```

---

## Pipeline Stages

### Stage 1 — Enhancement
| Module | Technique | Purpose |
|---|---|---|
| color_correction.py | Red channel boost + Gray World + Histogram Stretch | Restore colors lost to water absorption |
| clahe.py | CLAHE (LAB) + Unsharp Mask + Gamma | Local contrast, sharpness, brightness |
| dehazing.py | Bilateral filter + Dark Channel Prior | Remove noise and turbidity haze |

### Stage 2 — Detection
| Module | Technique | Detects |
|---|---|---|
| motion_detector.py | MOG2 + HOG | Moving divers, swimmers, UUVs |
| blob_detector.py | Blob + Contour + Hough Circles | Mines, devices, foreign objects |
| yolo_detector.py | YOLOv4 via cv2.dnn | Persons, boats, packages (COCO) |

### Stage 3 — Classification & Tracking
| Module | Role |
|---|---|
| ThreatClassifier | Assigns CRITICAL / HIGH / MEDIUM / LOW / CLEAR |
| MultiObjectTracker | CSRT-based track IDs across frames |
| AlertSystem | Cooldown-deduped alerts logged to JSON |

---

## Threat Levels
| Level | Color | Examples |
|---|---|---|
| CRITICAL | Red | Diver in restricted zone, mine candidate |
| HIGH | Orange-red | Fast-moving unknown, vessel, person outside zone |
| MEDIUM | Orange | Unidentified stationary object |
| LOW | Yellow | Marine life |
| CLEAR | Green | Background / false positive |

---

## Output
- `output/annotated_output.mp4` — annotated video with threat overlays
- `output/alerts.json` — timestamped alert log
- `output/frames/` — individual frames (if `--save-frames`)

---

## Custom YOLO Model
For best performance, train a custom YOLO model on underwater datasets:
- SUIM dataset (underwater imagery segmentation)
- URPC dataset (underwater robot picking contest)

Export to ONNX and load with:
```python
from detect.yolo_detector import load_onnx_model
detector = load_onnx_model("custom_underwater.onnx", "classes.names")
```
