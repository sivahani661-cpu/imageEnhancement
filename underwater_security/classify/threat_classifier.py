"""
Threat Classifier & Object Tracker
--------------------------------------
Classifies detected objects into threat levels,
then tracks them across frames using CSRT tracker.

Threat levels:
  CRITICAL - Diver / armed device near boundary
  HIGH     - Unknown fast-moving object
  MEDIUM   - Suspicious stationary object
  LOW      - Marine life or known non-threat
  CLEAR    - Background / false positive
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from enum import Enum
import time


class ThreatLevel(Enum):
    CRITICAL = 4
    HIGH     = 3
    MEDIUM   = 2
    LOW      = 1
    CLEAR    = 0


THREAT_COLOR = {
    ThreatLevel.CRITICAL: (0, 0, 255),    # Red
    ThreatLevel.HIGH:     (0, 100, 255),  # Orange-red
    ThreatLevel.MEDIUM:   (0, 165, 255),  # Orange
    ThreatLevel.LOW:      (0, 200, 200),  # Yellow
    ThreatLevel.CLEAR:    (0, 200, 0),    # Green
}


# ── Threat Classifier ─────────────────────────────────────────────────────────

@dataclass
class ClassifiedThreat:
    detection: dict
    threat_level: ThreatLevel
    reason: str
    timestamp: float = field(default_factory=time.time)
    track_id: Optional[int] = None


class ThreatClassifier:
    """
    Rule-based classifier that assigns threat levels to detections
    based on shape, motion, size, and class labels.
    """

    def __init__(self,
                 zone_bounds: Optional[Tuple[int, int, int, int]] = None,
                 motion_speed_threshold: float = 3.0,
                 min_diver_area: int = 4000):
        """
        Args:
            zone_bounds: (x1, y1, x2, y2) restricted perimeter zone.
                         Detections inside get bumped up a threat level.
            motion_speed_threshold: Speed (px/frame) above which fast-mover = HIGH threat
            min_diver_area: Minimum bbox area to classify as a diver
        """
        self.zone = zone_bounds
        self.speed_threshold = motion_speed_threshold
        self.min_diver_area = min_diver_area

    def _in_restricted_zone(self, bbox: Tuple) -> bool:
        if self.zone is None:
            return False
        x, y, w, h = bbox
        zx1, zy1, zx2, zy2 = self.zone
        return not (x + w < zx1 or x > zx2 or y + h < zy1 or y > zy2)

    def classify(self, detection: dict, motion_speed: float = 0.0) -> ClassifiedThreat:
        """
        Classify a single detection.

        Args:
            detection: Detection dict from any detector module
            motion_speed: Speed of this object from optical flow (px/frame)
        """
        det_type = detection.get('type', '')
        class_name = detection.get('class_name', detection.get('class', ''))
        conf = detection.get('confidence', 0.5)
        bbox = detection.get('bbox', (0, 0, 0, 0))
        area = detection.get('area', bbox[2] * bbox[3])
        in_zone = self._in_restricted_zone(bbox)

        # ── CRITICAL ──────────────────────────────────────────────────────────
        if class_name == 'person' or det_type == 'diver_shape':
            level = ThreatLevel.CRITICAL if in_zone else ThreatLevel.HIGH
            reason = f"Human/diver detected {'in restricted zone' if in_zone else ''}".strip()
            return ClassifiedThreat(detection, level, reason)

        if class_name in ('mine_candidate', 'circular_threat') or det_type == 'circular_threat':
            level = ThreatLevel.CRITICAL
            reason = "Circular device — mine candidate"
            return ClassifiedThreat(detection, level, reason)

        # ── HIGH ──────────────────────────────────────────────────────────────
        if motion_speed > self.speed_threshold:
            level = ThreatLevel.CRITICAL if in_zone else ThreatLevel.HIGH
            reason = f"Fast-moving object ({motion_speed:.1f} px/frame)"
            return ClassifiedThreat(detection, level, reason)

        if class_name in ('boat', 'vehicle', 'submarine'):
            level = ThreatLevel.HIGH
            reason = f"Vessel class: {class_name}"
            return ClassifiedThreat(detection, level, reason)

        if class_name in ('suitcase', 'backpack', 'bottle') and in_zone:
            level = ThreatLevel.HIGH
            reason = f"Suspicious package in restricted zone: {class_name}"
            return ClassifiedThreat(detection, level, reason)

        # ── MEDIUM ────────────────────────────────────────────────────────────
        if det_type in ('contour_object', 'blob_object') and conf > 0.5:
            level = ThreatLevel.MEDIUM if not in_zone else ThreatLevel.HIGH
            reason = f"Unidentified object ({class_name or det_type})"
            return ClassifiedThreat(detection, level, reason)

        if class_name == 'unknown_object':
            level = ThreatLevel.MEDIUM
            reason = "Unknown foreign object"
            return ClassifiedThreat(detection, level, reason)

        # ── LOW ───────────────────────────────────────────────────────────────
        if class_name in ('bird', 'fish', 'dog', 'cat', 'horse', 'sheep', 'cow'):
            return ClassifiedThreat(detection, ThreatLevel.LOW, f"Marine/wildlife: {class_name}")

        # ── CLEAR ─────────────────────────────────────────────────────────────
        return ClassifiedThreat(detection, ThreatLevel.CLEAR, "Non-threat or low confidence")

    def classify_all(self, detections: List[dict], speeds: Optional[Dict[int, float]] = None) -> List[ClassifiedThreat]:
        """Classify a list of detections."""
        speeds = speeds or {}
        return [self.classify(det, speeds.get(i, 0.0)) for i, det in enumerate(detections)]


# ── Object Tracker ─────────────────────────────────────────────────────────────

class MultiObjectTracker:
    """
    Tracks multiple objects across frames using CSRT tracker.
    Assigns persistent track IDs to detections.
    CSRT: discriminative correlation filter — best accuracy for underwater use.
    """

    def __init__(self, max_lost_frames: int = 30):
        self.tracks: Dict[int, dict] = {}       # track_id -> track state
        self.next_id = 1
        self.max_lost = max_lost_frames

    def _iou(self, b1, b2) -> float:
        """Intersection-over-Union between two bboxes (x,y,w,h)."""
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
        inter = ix * iy
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union > 0 else 0.0

    def _best_match(self, new_bbox, iou_threshold: float = 0.3) -> Optional[int]:
        """Find existing track closest to new_bbox."""
        best_id, best_iou = None, iou_threshold
        for tid, track in self.tracks.items():
            iou = self._iou(new_bbox, track['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_id = tid
        return best_id

    def update(self, frame: np.ndarray, detections: List[dict]) -> List[dict]:
        """
        Update tracker with new detections.
        Returns detections with 'track_id' and 'track_age' added.
        """
        matched_ids = set()
        updated_dets = []

        for det in detections:
            bbox = det['bbox']
            match_id = self._best_match(bbox)

            if match_id is not None:
                self.tracks[match_id].update({
                    'bbox': bbox,
                    'last_seen': 0,
                    'age': self.tracks[match_id]['age'] + 1
                })
                matched_ids.add(match_id)
                det['track_id'] = match_id
                det['track_age'] = self.tracks[match_id]['age']
            else:
                # New track
                self.tracks[self.next_id] = {
                    'bbox': bbox,
                    'last_seen': 0,
                    'age': 1
                }
                det['track_id'] = self.next_id
                det['track_age'] = 1
                self.next_id += 1

            updated_dets.append(det)

        # Age out unmatched tracks
        for tid in list(self.tracks.keys()):
            if tid not in matched_ids:
                self.tracks[tid]['last_seen'] += 1
                if self.tracks[tid]['last_seen'] > self.max_lost:
                    del self.tracks[tid]

        return updated_dets


# ── Alert System ──────────────────────────────────────────────────────────────

class AlertSystem:
    """
    Generates timestamped alerts for high/critical threats.
    Deduplicates alerts using a cooldown per track ID.
    """

    def __init__(self, cooldown_seconds: float = 5.0):
        self.cooldown = cooldown_seconds
        self.last_alert: Dict[int, float] = {}
        self.alert_log: List[dict] = []

    def check_and_alert(self, threats: List[ClassifiedThreat]) -> List[dict]:
        """
        For each threat at HIGH or CRITICAL level, generate an alert if not in cooldown.
        Returns list of new alerts.
        """
        new_alerts = []
        now = time.time()

        for threat in threats:
            if threat.threat_level.value < ThreatLevel.HIGH.value:
                continue

            track_id = threat.detection.get('track_id', -1)
            last = self.last_alert.get(track_id, 0)
            if now - last < self.cooldown:
                continue

            alert = {
                'timestamp': now,
                'level': threat.threat_level.name,
                'reason': threat.reason,
                'bbox': threat.detection.get('bbox'),
                'track_id': track_id,
                'confidence': threat.detection.get('confidence', 0)
            }
            self.last_alert[track_id] = now
            self.alert_log.append(alert)
            new_alerts.append(alert)

            print(f"[ALERT] {threat.threat_level.name} | {threat.reason} | Track #{track_id}")

        return new_alerts


# ── Frame Annotator ────────────────────────────────────────────────────────────

def annotate_threats(frame: np.ndarray, threats: List[ClassifiedThreat], alerts: List[dict]) -> np.ndarray:
    """Annotate frame with threat levels, track IDs, and alert overlays."""
    out = frame.copy()

    for threat in threats:
        x, y, w, h = threat.detection.get('bbox', (0, 0, 0, 0))
        color = THREAT_COLOR[threat.threat_level]
        tid = threat.detection.get('track_id', '?')
        age = threat.detection.get('track_age', 0)

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"[{threat.threat_level.name}] ID:{tid} age:{age}"
        cv2.putText(out, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(out, threat.reason[:40], (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Alert banner
    if alerts:
        cv2.rectangle(out, (0, 0), (out.shape[1], 40), (0, 0, 180), -1)
        msg = f"!! ALERT: {alerts[-1]['level']} - {alerts[-1]['reason'][:60]}"
        cv2.putText(out, msg, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Timestamp
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(out, ts, (out.shape[1] - 200, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return out


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    # Simulate a detection to test classification
    fake_detection = {
        'bbox': (100, 100, 80, 160),
        'area': 12800,
        'confidence': 0.82,
        'class_name': 'person',
        'type': 'yolo'
    }
    classifier = ThreatClassifier(zone_bounds=(50, 50, 600, 400))
    result = classifier.classify(fake_detection, motion_speed=1.5)
    print(f"Threat level: {result.threat_level.name}")
    print(f"Reason: {result.reason}")
