"""
Underwater Naval Security — Main Pipeline
==========================================
Ties all stages together:
  1. Enhancement  (color → CLAHE → denoise/dehaze)
  2. Detection    (motion + object + optional YOLO)
  3. Classification & Tracking
  4. Alert output + annotated video/frames

Usage:
    # Process a video file
    python main.py --source input.mp4 --output output/

    # Live camera or ROV stream
    python main.py --source 0
    python main.py --source rtsp://192.168.1.10/stream

    # Enable YOLO (requires weights)
    python main.py --source input.mp4 --yolo-weights yolov4.weights --yolo-cfg yolov4.cfg

    # Show side-by-side comparison
    python main.py --source input.mp4 --compare
"""

import cv2
import argparse
import os
import sys
import time
from typing import Optional

# ── Imports from our modules ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from enhance.color_correction import color_correct
from enhance.clahe            import enhance_contrast
from enhance.dehazing         import denoise_and_dehaze

from detect.motion_detector   import MotionDetector, OpticalFlowDetector, annotate_frame
from detect.blob_detector     import ObjectDetector, annotate_objects

from classify.threat_classifier import ThreatClassifier, MultiObjectTracker, AlertSystem, annotate_threats

from utils.video_io import (
    open_source, frame_iter, make_writer,
    save_frame, save_alert_log, side_by_side, add_timestamp
)


# ── Enhancement pipeline ──────────────────────────────────────────────────────

def enhance_frame(frame, depth_factor: float = 1.4) -> object:
    """Run the full 3-stage enhancement pipeline on a single frame."""
    img = color_correct(frame, depth_factor=depth_factor)
    img = enhance_contrast(img, clahe_clip=3.0, sharpen_strength=1.4, gamma=1.15)
    img = denoise_and_dehaze(img, use_nlm=False, use_dcp=False)
    return img


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    source,
    output_dir: str = "output",
    yolo_weights: Optional[str] = None,
    yolo_cfg: Optional[str] = None,
    show_display: bool = True,
    save_video: bool = True,
    save_frames: bool = False,
    show_compare: bool = False,
    depth_factor: float = 1.4,
    restricted_zone=None,
):
    os.makedirs(output_dir, exist_ok=True)

    # ── Open source ───────────────────────────────────────────────────────────
    cap = open_source(source)

    # ── Output video writer ───────────────────────────────────────────────────
    writer = None
    if save_video:
        out_path = os.path.join(output_dir, "annotated_output.mp4")
        writer = make_writer(cap, out_path)

    # ── Detectors ─────────────────────────────────────────────────────────────
    motion_det = MotionDetector(min_area=600)
    flow_det   = OpticalFlowDetector(speed_threshold=2.5)
    obj_det    = ObjectDetector()

    yolo_det = None
    if yolo_weights and os.path.exists(yolo_weights):
        from detect.yolo_detector import YOLODetector
        yolo_det = YOLODetector(yolo_weights, yolo_cfg or "", confidence_threshold=0.45)
        print("[YOLO] Enabled")
    else:
        print("[YOLO] Not loaded — using classical detectors only")

    # ── Classifier / Tracker / Alert ──────────────────────────────────────────
    classifier = ThreatClassifier(zone_bounds=restricted_zone)
    tracker    = MultiObjectTracker(max_lost_frames=25)
    alert_sys  = AlertSystem(cooldown_seconds=5.0)

    # ── Loop ──────────────────────────────────────────────────────────────────
    frame_idx = 0
    fps_timer = time.time()
    fps = 0.0

    print(f"\n[Pipeline] Running... Press 'q' to quit | Display: {show_display}\n")

    for frame in frame_iter(cap):
        frame_idx += 1

        # ── Stage 1: Enhancement ──────────────────────────────────────────────
        enhanced = enhance_frame(frame, depth_factor)

        # ── Stage 2: Detection ────────────────────────────────────────────────
        all_dets = []

        # Motion (foreground mask)
        _, motion_dets = motion_det.detect(enhanced)
        all_dets.extend(motion_dets)

        # Optical flow speeds (for per-detection speed estimate)
        _, flow_mask = flow_det.detect(enhanced)

        # Object shapes (blob + contour + circles)
        obj_dets = obj_det.detect(enhanced)
        all_dets.extend(obj_dets)

        # YOLO (if loaded)
        if yolo_det:
            yolo_dets = yolo_det.detect(enhanced)
            all_dets.extend(yolo_dets)

        # ── Stage 3: Track + Classify ─────────────────────────────────────────
        tracked_dets = tracker.update(enhanced, all_dets)
        threats      = classifier.classify_all(tracked_dets)
        alerts       = alert_sys.check_and_alert(threats)

        # ── Stage 4: Annotate ─────────────────────────────────────────────────
        annotated = annotate_threats(enhanced, threats, alerts)
        annotated = add_timestamp(annotated)

        # FPS overlay
        if frame_idx % 10 == 0:
            elapsed = time.time() - fps_timer
            fps = 10.0 / elapsed if elapsed > 0 else 0
            fps_timer = time.time()
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        # Restricted zone outline
        if restricted_zone:
            x1, y1, x2, y2 = restricted_zone
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 1)
            cv2.putText(annotated, "RESTRICTED", (x1 + 4, y1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ── Output ────────────────────────────────────────────────────────────
        display_frame = side_by_side(frame, annotated) if show_compare else annotated

        if writer:
            writer.write(annotated)

        if save_frames and frame_idx % 30 == 0:
            save_frame(annotated, os.path.join(output_dir, "frames"), frame_idx=frame_idx)

        if show_display:
            cv2.imshow("Underwater Naval Security", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[Pipeline] Stopped by user.")
                break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Save alert log
    log_path = os.path.join(output_dir, "alerts.json")
    save_alert_log(alert_sys.alert_log, log_path)

    print(f"\n[Done] Frames processed: {frame_idx}")
    print(f"[Done] Total alerts: {len(alert_sys.alert_log)}")
    if save_video:
        print(f"[Done] Video saved: {os.path.join(output_dir, 'annotated_output.mp4')}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Underwater Naval Security Pipeline")
    parser.add_argument("--source",       default="0",  help="Video file, camera index, or RTSP URL")
    parser.add_argument("--output",       default="output", help="Output directory")
    parser.add_argument("--yolo-weights", default=None, help="Path to YOLO .weights or .onnx file")
    parser.add_argument("--yolo-cfg",     default=None, help="Path to YOLO .cfg file")
    parser.add_argument("--depth",        type=float, default=1.4, help="Red channel boost factor (1.0–2.5)")
    parser.add_argument("--no-display",   action="store_true", help="Disable live display window")
    parser.add_argument("--no-save",      action="store_true", help="Disable video saving")
    parser.add_argument("--save-frames",  action="store_true", help="Save individual frames")
    parser.add_argument("--compare",      action="store_true", help="Show original vs enhanced side-by-side")
    parser.add_argument("--zone",         nargs=4, type=int, metavar=("X1","Y1","X2","Y2"),
                                          help="Restricted zone bounding box in pixels")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    zone   = tuple(args.zone) if args.zone else None

    run_pipeline(
        source         = source,
        output_dir     = args.output,
        yolo_weights   = args.yolo_weights,
        yolo_cfg       = args.yolo_cfg,
        show_display   = not args.no_display,
        save_video     = not args.no_save,
        save_frames    = args.save_frames,
        show_compare   = args.compare,
        depth_factor   = args.depth,
        restricted_zone= zone,
    )
