"""
Motion-Based Diver Detection
------------------------------
Detects moving objects (divers, swimmers, UUVs) using:
- MOG2 Background Subtraction
- Optical Flow (Farneback)
- HOG Person Descriptor (for human shape detection)
"""

import cv2
import numpy as np
from typing import List, Tuple


# ── Background Subtraction ─────────────────────────────────────────────────────

class MotionDetector:
    """
    Detects moving objects in underwater video streams.
    Uses MOG2 (Mixture of Gaussians) background model.
    """

    def __init__(self,
                 history: int = 500,
                 var_threshold: float = 50,
                 detect_shadows: bool = False,
                 min_area: int = 800):
        """
        Args:
            history: Number of frames to build background model
            var_threshold: Sensitivity (lower = more sensitive)
            detect_shadows: Whether to flag shadow regions
            min_area: Minimum contour area to consider as a detection
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows
        )
        self.min_area = min_area
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        Run motion detection on a single frame.

        Returns:
            mask: Binary foreground mask
            detections: List of dicts with bbox, area, centroid
        """
        fg_mask = self.bg_subtractor.apply(frame)

        # Morphological cleanup: remove noise, fill gaps
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
        fg_mask = cv2.dilate(fg_mask, self.kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            cx = int(M['m10'] / M['m00']) if M['m00'] != 0 else x + w // 2
            cy = int(M['m01'] / M['m00']) if M['m00'] != 0 else y + h // 2

            detections.append({
                'bbox': (x, y, w, h),
                'area': area,
                'centroid': (cx, cy),
                'type': 'motion'
            })

        return fg_mask, detections


# ── Optical Flow ───────────────────────────────────────────────────────────────

class OpticalFlowDetector:
    """
    Farneback dense optical flow to detect direction and speed of movement.
    Good for distinguishing fast-moving threats from slow marine life.
    """

    def __init__(self, speed_threshold: float = 2.5):
        self.prev_gray = None
        self.speed_threshold = speed_threshold  # pixels/frame

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            flow_magnitude: Per-pixel speed map
            flow_mask: Binary mask of fast-moving regions
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros(gray.shape, dtype=np.float32), np.zeros(gray.shape, dtype=np.uint8)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        self.prev_gray = gray

        fast_mask = (magnitude > self.speed_threshold).astype(np.uint8) * 255
        return magnitude, fast_mask

    def visualize_flow(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """Create HSV visualization of optical flow direction and speed."""
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros_like(frame)
        hsv[..., 1] = 255
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ── HOG Human Shape Detector ───────────────────────────────────────────────────

class DiverShapeDetector:
    """
    Uses HOG (Histogram of Oriented Gradients) to detect human-shaped
    objects in enhanced frames. Works without retraining on underwater data
    as a first-pass shape filter.
    """

    def __init__(self, win_stride: int = 8, padding: int = 8, scale: float = 1.05):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.win_stride = (win_stride, win_stride)
        self.padding = (padding, padding)
        self.scale = scale

    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Detect human-shaped regions in frame.
        Returns list of detections with bbox and weight.
        """
        # HOG works better on grayscale, slightly upscaled
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        boxes, weights = self.hog.detectMultiScale(
            gray,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale
        )

        detections = []
        for i, (x, y, w, h) in enumerate(boxes):
            detections.append({
                'bbox': (x, y, w, h),
                'confidence': float(weights[i]) if len(weights) > i else 0.5,
                'type': 'diver_shape'
            })
        return detections


# ── Annotator ─────────────────────────────────────────────────────────────────

def annotate_frame(frame: np.ndarray, detections: List[dict], label: str = "MOTION") -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    out = frame.copy()
    for det in detections:
        x, y, w, h = det['bbox']
        conf = det.get('confidence', 1.0)
        color = (0, 0, 255)  # Red for threats

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        tag = f"{label} {conf:.2f}" if conf < 1.0 else label
        cv2.putText(out, tag, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Centroid dot
        if 'centroid' in det:
            cx, cy = det['centroid']
            cv2.circle(out, (cx, cy), 4, (0, 255, 255), -1)

    return out


# ── Demo: process a video file ─────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    source = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1] if len(sys.argv) > 1 else 0

    cap = cv2.VideoCapture(source)
    motion = MotionDetector(min_area=600)
    flow_det = OpticalFlowDetector(speed_threshold=2.0)

    print("Press 'q' to quit")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        mask, detections = motion.detect(frame)
        annotated = annotate_frame(frame, detections)

        cv2.imshow("Motion Detection", annotated)
        cv2.imshow("Foreground Mask", mask)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
