"""
YOLO-Based Deep Learning Detector
------------------------------------
Uses OpenCV's DNN module to run YOLO (v4 or v8 ONNX) inference.
No PyTorch/TensorFlow required — runs fully through cv2.dnn.

Setup:
  Download YOLOv4:
    wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
    wget https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg
    wget https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names

  Or for custom underwater model, export to ONNX and use load_onnx().
"""

import cv2
import numpy as np
from typing import List, Optional
import os


COCO_CLASSES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Naval-relevant classes from COCO
NAVAL_THREAT_CLASSES = {"person", "boat", "bottle", "sports ball", "suitcase", "backpack"}


class YOLODetector:
    """
    YOLOv4 detector using OpenCV DNN backend.
    Can be used with pre-trained COCO weights or a custom underwater model.
    """

    def __init__(self,
                 weights_path: str,
                 config_path: str,
                 names_path: Optional[str] = None,
                 confidence_threshold: float = 0.45,
                 nms_threshold: float = 0.4,
                 input_size: tuple = (416, 416),
                 use_gpu: bool = False):
        """
        Args:
            weights_path: Path to .weights file (YOLOv4) or .onnx file
            config_path: Path to .cfg file (not needed for ONNX)
            names_path: Path to .names file (class labels)
            confidence_threshold: Min confidence to keep a detection
            nms_threshold: NMS IoU threshold (lower = fewer overlapping boxes)
            input_size: Model input resolution (416x416 or 608x608)
            use_gpu: Enable CUDA backend if available
        """
        self.conf_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size

        # Load class names
        if names_path and os.path.exists(names_path):
            with open(names_path) as f:
                self.classes = [line.strip() for line in f.readlines()]
        else:
            self.classes = COCO_CLASSES

        # Load model
        if weights_path.endswith(".onnx"):
            self.net = cv2.dnn.readNetFromONNX(weights_path)
        else:
            self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)

        # GPU acceleration
        if use_gpu:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # Get output layer names
        layer_names = self.net.getLayerNames()
        unconnected = self.net.getUnconnectedOutLayers()
        if isinstance(unconnected[0], (list, np.ndarray)):
            self.output_layers = [layer_names[i[0] - 1] for i in unconnected]
        else:
            self.output_layers = [layer_names[i - 1] for i in unconnected]

        print(f"[YOLO] Loaded: {os.path.basename(weights_path)} | Classes: {len(self.classes)}")

    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Run YOLO detection on a frame.

        Returns:
            List of detections: bbox (x,y,w,h), class_name, confidence, class_id
        """
        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, self.input_size,
            swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        boxes, confidences, class_ids = [], [], []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

                if confidence < self.conf_threshold:
                    continue

                # YOLO returns center x,y and width,height (normalized)
                cx = int(detection[0] * w)
                cy = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)
                x = int(cx - bw / 2)
                y = int(cy - bh / 2)

                boxes.append([x, y, bw, bh])
                confidences.append(confidence)
                class_ids.append(class_id)

        # Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)

        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, bw, bh = boxes[i]
                class_name = self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else "unknown"
                is_threat = class_name in NAVAL_THREAT_CLASSES

                detections.append({
                    'bbox': (max(0, x), max(0, y), bw, bh),
                    'centroid': (x + bw // 2, y + bh // 2),
                    'class_name': class_name,
                    'class_id': class_ids[i],
                    'confidence': confidences[i],
                    'is_threat': is_threat,
                    'type': 'yolo'
                })

        return detections

    def detect_video(self, source=0, output_path: Optional[str] = None):
        """
        Process a video stream and optionally save annotated output.
        """
        cap = cv2.VideoCapture(source)
        writer = None

        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(output_path, fourcc, fps, (fw, fh))

        print("Processing video... Press 'q' to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            detections = self.detect(frame)
            annotated = annotate_yolo(frame, detections, self.classes)

            if writer:
                writer.write(annotated)

            cv2.imshow("YOLO Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


def annotate_yolo(frame: np.ndarray, detections: List[dict], classes: List[str]) -> np.ndarray:
    """Draw YOLO detections with color-coded threat/non-threat labels."""
    out = frame.copy()
    np.random.seed(42)
    colors = {c: tuple(int(x) for x in np.random.randint(50, 220, 3)) for c in classes}

    for det in detections:
        x, y, w, h = det['bbox']
        name = det['class_name']
        conf = det['confidence']
        is_threat = det.get('is_threat', False)

        color = (0, 0, 255) if is_threat else colors.get(name, (100, 255, 100))
        label = f"{'[THREAT] ' if is_threat else ''}{name} {conf:.2f}"

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(out, (x, y - lh - 10), (x + lw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Frame counter / threat count overlay
    threat_count = sum(1 for d in detections if d.get('is_threat'))
    cv2.putText(out, f"Threats: {threat_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if threat_count > 0 else (0, 200, 0), 2)

    return out


# ── Factory: load without config for ONNX models ──────────────────────────────
def load_onnx_model(onnx_path: str, names_path: Optional[str] = None, **kwargs) -> YOLODetector:
    """Convenience loader for ONNX-exported YOLOv8 models."""
    return YOLODetector(
        weights_path=onnx_path,
        config_path="",        # Not needed for ONNX
        names_path=names_path,
        **kwargs
    )


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    weights = sys.argv[1] if len(sys.argv) > 1 else "yolov4.weights"
    config  = sys.argv[2] if len(sys.argv) > 2 else "yolov4.cfg"
    source  = sys.argv[3] if len(sys.argv) > 3 else "0"
    source  = int(source) if source.isdigit() else source

    if not os.path.exists(weights):
        print(f"Weights not found: {weights}")
        print("Download: wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights")
        sys.exit(1)

    detector = YOLODetector(weights, config)
    detector.detect_video(source, output_path="yolo_output.mp4")
