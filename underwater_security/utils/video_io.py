"""
Utility Helpers
-----------------
Video capture, frame saving, output writing, and logging.
"""

import cv2
import numpy as np
import os
import json
import time
from typing import Optional, Iterator


def open_source(source) -> cv2.VideoCapture:
    """
    Open a video source: file path, RTSP URL, or camera index.
    Example sources:
        0                          -> Default webcam
        "video.mp4"                -> Video file
        "rtsp://192.168.1.1/..."   -> IP camera / ROV stream
    """
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    print(f"[VideoCapture] Opened: {source} | "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {cap.get(cv2.CAP_PROP_FPS):.1f}fps")
    return cap


def frame_iter(cap: cv2.VideoCapture, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Iterate over video frames, optionally capping at max_frames."""
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
        count += 1
        if max_frames and count >= max_frames:
            break


def make_writer(cap: cv2.VideoCapture, output_path: str) -> cv2.VideoWriter:
    """Create a VideoWriter matching input resolution and FPS."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    print(f"[VideoWriter] Output: {output_path} | {w}x{h} @ {fps}fps")
    return writer


def save_frame(frame: np.ndarray, output_dir: str, prefix: str = "frame", frame_idx: int = 0) -> str:
    """Save a single annotated frame as JPEG."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{prefix}_{frame_idx:06d}.jpg"
    path = os.path.join(output_dir, filename)
    cv2.imwrite(path, frame)
    return path


def save_alert_log(alerts: list, path: str = "alerts.json"):
    """Write alert log to JSON file."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(alerts, f, indent=2, default=str)
    print(f"[AlertLog] Saved {len(alerts)} alerts → {path}")


def resize_frame(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """Resize frame to target width preserving aspect ratio."""
    h, w = frame.shape[:2]
    scale = width / w
    new_h = int(h * scale)
    return cv2.resize(frame, (width, new_h))


def add_timestamp(frame: np.ndarray) -> np.ndarray:
    """Burn current timestamp onto frame (bottom-right corner)."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC")
    h, w = frame.shape[:2]
    cv2.putText(frame, ts, (w - 240, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return frame


def side_by_side(original: np.ndarray, enhanced: np.ndarray, label_left="Original", label_right="Enhanced") -> np.ndarray:
    """Create a side-by-side comparison frame for display."""
    h = max(original.shape[0], enhanced.shape[0])
    orig_r = cv2.resize(original, (original.shape[1], h))
    enh_r  = cv2.resize(enhanced, (enhanced.shape[1], h))
    combined = np.hstack([orig_r, enh_r])
    cv2.putText(combined, label_left,  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(combined, label_right, (orig_r.shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return combined
