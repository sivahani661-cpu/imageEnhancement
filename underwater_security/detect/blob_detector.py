"""
Object Detection: Mines, Devices & Foreign Objects
-----------------------------------------------------
Detects suspicious stationary or slow-moving objects using:
- Blob Detection (shape, size, circularity)
- Contour Analysis (area, aspect ratio, solidity)
- Edge-based detection (Canny + Hough)
"""

import cv2
import numpy as np
from typing import List, Tuple


# ── Blob Detector ──────────────────────────────────────────────────────────────

class BlobObjectDetector:
    """
    Detects circular/elliptical objects like mines, sensors, or devices
    using SimpleBlobDetector.
    """

    def __init__(self,
                 min_area: float = 300,
                 max_area: float = 50000,
                 min_circularity: float = 0.4,
                 min_inertia: float = 0.2):
        params = cv2.SimpleBlobDetector_Params()

        params.filterByArea = True
        params.minArea = min_area
        params.maxArea = max_area

        params.filterByCircularity = True
        params.minCircularity = min_circularity

        params.filterByInertia = True
        params.minInertiaRatio = min_inertia

        params.filterByConvexity = True
        params.minConvexity = 0.7

        params.filterByColor = False

        self.detector = cv2.SimpleBlobDetector_create(params)

    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Detect blobs in the image.
        Returns list of detections with center, radius, and size.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Invert: blob detector looks for dark blobs; underwater objects may be bright
        inverted = cv2.bitwise_not(gray)

        keypoints = self.detector.detect(inverted)

        detections = []
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            r = int(kp.size / 2)
            detections.append({
                'bbox': (x - r, y - r, r * 2, r * 2),
                'centroid': (x, y),
                'radius': r,
                'area': np.pi * r * r,
                'type': 'blob_object',
                'confidence': 0.6
            })
        return detections


# ── Contour-Based Detector ─────────────────────────────────────────────────────

class ContourObjectDetector:
    """
    Finds suspicious objects by contour shape analysis.
    Filters on: area, solidity, aspect ratio, and extent.
    Useful for detecting rectangular devices, cylinders, or irregular threats.
    """

    def __init__(self,
                 min_area: int = 500,
                 max_area: int = 80000,
                 min_solidity: float = 0.5,
                 max_aspect_ratio: float = 5.0):
        self.min_area = min_area
        self.max_area = max_area
        self.min_solidity = min_solidity
        self.max_aspect_ratio = max_aspect_ratio

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        return closed

    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Detect foreign objects by contour shape properties.
        Returns list of detections with shape metrics.
        """
        binary = self._preprocess(frame)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area <= area <= self.max_area):
                continue

            # Solidity: how filled is the contour's convex hull?
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0

            if solidity < self.min_solidity:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = max(w, h) / max(min(w, h), 1)

            if aspect_ratio > self.max_aspect_ratio:
                continue

            M = cv2.moments(cnt)
            cx = int(M['m10'] / M['m00']) if M['m00'] != 0 else x + w // 2
            cy = int(M['m01'] / M['m00']) if M['m00'] != 0 else y + h // 2

            # Shape class heuristic
            if aspect_ratio < 1.4 and solidity > 0.8:
                obj_class = "circular_device"
            elif aspect_ratio > 2.5:
                obj_class = "cylindrical_object"
            else:
                obj_class = "unknown_object"

            detections.append({
                'bbox': (x, y, w, h),
                'centroid': (cx, cy),
                'area': area,
                'solidity': solidity,
                'aspect_ratio': aspect_ratio,
                'class': obj_class,
                'type': 'contour_object',
                'confidence': min(0.9, solidity)
            })

        return detections


# ── Edge + Hough Circle Detector ──────────────────────────────────────────────

class CircularObjectDetector:
    """
    Hough Circle Transform to detect mine-like circular objects.
    Most reliable for spherical underwater mines or sensor buoys.
    """

    def __init__(self,
                 dp: float = 1.2,
                 min_dist: int = 40,
                 param1: int = 60,
                 param2: int = 35,
                 min_radius: int = 10,
                 max_radius: int = 200):
        self.dp = dp
        self.min_dist = min_dist
        self.param1 = param1
        self.param2 = param2
        self.min_radius = min_radius
        self.max_radius = max_radius

    def detect(self, frame: np.ndarray) -> List[dict]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        detections = []
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0]:
                x, y, r = int(c[0]), int(c[1]), int(c[2])
                detections.append({
                    'bbox': (x - r, y - r, r * 2, r * 2),
                    'centroid': (x, y),
                    'radius': r,
                    'type': 'circular_threat',
                    'class': 'mine_candidate',
                    'confidence': 0.75
                })
        return detections


# ── Combined Object Detector ───────────────────────────────────────────────────

class ObjectDetector:
    """Runs all object detectors and merges results."""

    def __init__(self):
        self.blob = BlobObjectDetector()
        self.contour = ContourObjectDetector()
        self.circle = CircularObjectDetector()

    def detect(self, frame: np.ndarray) -> List[dict]:
        all_dets = []
        all_dets.extend(self.blob.detect(frame))
        all_dets.extend(self.contour.detect(frame))
        all_dets.extend(self.circle.detect(frame))
        return all_dets


def annotate_objects(frame: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Draw bounding boxes with class and confidence labels."""
    out = frame.copy()
    color_map = {
        'circular_threat': (0, 0, 255),
        'mine_candidate':  (0, 0, 255),
        'blob_object':     (0, 165, 255),
        'contour_object':  (255, 165, 0),
        'unknown_object':  (200, 200, 0),
    }
    for det in detections:
        x, y, w, h = det['bbox']
        det_type = det.get('class', det.get('type', 'object'))
        color = color_map.get(det_type, (180, 180, 180))
        conf = det.get('confidence', 1.0)

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"{det_type} {conf:.2f}"
        cv2.putText(out, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if 'centroid' in det:
            cx, cy = det['centroid']
            cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 10, 2)

    return out


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {path}")
        sys.exit(1)

    detector = ObjectDetector()
    detections = detector.detect(img)
    result = annotate_objects(img, detections)

    cv2.imwrite("object_detected.jpg", result)
    print(f"Found {len(detections)} objects")
    for d in detections:
        print(f"  {d['type']} | bbox={d['bbox']} | conf={d.get('confidence', '?'):.2f}")
