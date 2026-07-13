"""
Underwater Naval Security — Streamlit Web App
Run: streamlit run app.py
Opens at: http://localhost:8501
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import json
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Underwater Naval Security",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0a1628; }
    .stApp { background-color: #0a1628; color: #e0e8f0; }
    section[data-testid="stSidebar"] { background-color: #0d1f3c; }
    .metric-card {
        background: #0d2040;
        border: 1px solid #1e4080;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin: 4px;
    }
    .threat-critical { color: #ff4444; font-weight: bold; }
    .threat-high     { color: #ff8800; font-weight: bold; }
    .threat-medium   { color: #ffcc00; }
    .threat-low      { color: #44ccff; }
    .threat-clear    { color: #44ff88; }
    .alert-box {
        background: #3a0000;
        border: 2px solid #ff4444;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
    }
    h1, h2, h3 { color: #7eb8ff !important; }
    .stButton > button {
        background-color: #1a4080;
        color: white;
        border: 1px solid #2a60c0;
        border-radius: 8px;
        width: 100%;
    }
    .stButton > button:hover { background-color: #2a60c0; }
    div[data-testid="stMetricValue"] { color: #7eb8ff !important; font-size: 2rem !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ENHANCEMENT FUNCTIONS (inline — no external module needed)
# ══════════════════════════════════════════════════════════════════════════════

def color_correct(image, depth_factor=1.4):
    result = image.astype(np.float32)
    # Red boost
    result[:,:,2] = np.clip(result[:,:,2] * depth_factor, 0, 255)
    # Gray world
    mean_b = np.mean(result[:,:,0])
    mean_g = np.mean(result[:,:,1])
    mean_r = np.mean(result[:,:,2])
    mean_gray = (mean_b + mean_g + mean_r) / 3.0
    result[:,:,0] = np.clip(result[:,:,0] * (mean_gray / (mean_b + 1e-6)), 0, 255)
    result[:,:,1] = np.clip(result[:,:,1] * (mean_gray / (mean_g + 1e-6)), 0, 255)
    result[:,:,2] = np.clip(result[:,:,2] * (mean_gray / (mean_r + 1e-6)), 0, 255)
    # Histogram stretch
    out = np.zeros_like(result, dtype=np.uint8)
    for i in range(3):
        ch = result[:,:,i]
        mn, mx = ch.min(), ch.max()
        if mx - mn > 0:
            out[:,:,i] = ((ch - mn) / (mx - mn) * 255).astype(np.uint8)
    return out

def apply_clahe(image, clip_limit=3.0):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

def unsharp_mask(image, strength=1.4):
    blurred = cv2.GaussianBlur(image, (5,5), 0)
    return cv2.addWeighted(image, strength, blurred, -(strength-1), 0)

def gamma_correction(image, gamma=1.2):
    inv_gamma = 1.0 / gamma
    table = np.array([(i/255.0)**inv_gamma * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)

def bilateral_denoise(image):
    return cv2.bilateralFilter(image, 9, 75, 75)

def simple_dehaze(image, strength=0.4):
    result = image.astype(np.float32)
    haze = np.mean(result[:,:,0]) * strength
    result[:,:,0] = np.clip(result[:,:,0] - haze, 0, 255)
    result[:,:,1] = np.clip(result[:,:,1] - haze * 0.4, 0, 255)
    return result.astype(np.uint8)

def full_enhance(frame, depth_factor=1.4, clahe_clip=3.0, gamma=1.2, sharpen=1.4):
    img = color_correct(frame, depth_factor)
    img = gamma_correction(img, gamma)
    img = apply_clahe(img, clahe_clip)
    img = unsharp_mask(img, sharpen)
    img = bilateral_denoise(img)
    img = simple_dehaze(img)
    return img


# ══════════════════════════════════════════════════════════════════════════════
# DETECTION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

THREAT_COLORS = {
    'CRITICAL': (0, 0, 255),
    'HIGH':     (0, 100, 255),
    'MEDIUM':   (0, 165, 255),
    'LOW':      (0, 220, 220),
    'CLEAR':    (0, 200, 80),
}

def classify_detection(det, in_zone=False):
    det_type   = det.get('type', '')
    class_name = det.get('class', det_type)
    area       = det.get('area', 0)
    conf       = det.get('confidence', 0.5)

    if det_type == 'circular_threat':
        return 'CRITICAL', 'Circular device — mine candidate'
    if det_type == 'diver_shape' or (area > 6000 and det_type == 'motion'):
        lvl = 'CRITICAL' if in_zone else 'HIGH'
        return lvl, f"Human/diver detected {'in restricted zone' if in_zone else ''}"
    if in_zone and conf > 0.5:
        return 'HIGH', 'Object inside restricted zone'
    if det_type in ('contour_object', 'blob_object') and conf > 0.55:
        return 'MEDIUM', f'Unidentified object ({class_name})'
    if det_type == 'motion' and area > 1500:
        return 'LOW', 'Moving object detected'
    return 'CLEAR', 'Non-threat / background'

def detect_objects(frame, min_area=500, zone=None):
    detections = []

    # Contour detection
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges   = cv2.Canny(blurred, 30, 100)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > 100000:
            continue
        hull      = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity  = area / hull_area if hull_area > 0 else 0
        if solidity < 0.45:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ar = max(w,h) / max(min(w,h), 1)
        M  = cv2.moments(cnt)
        cx = int(M['m10']/M['m00']) if M['m00'] != 0 else x+w//2
        cy = int(M['m01']/M['m00']) if M['m00'] != 0 else y+h//2
        det_type = 'circular_threat' if ar < 1.4 and solidity > 0.82 else 'contour_object'
        in_zone  = _in_zone((x,y,w,h), zone)

        level, reason = classify_detection({
            'type': det_type, 'area': area, 'confidence': min(0.9, solidity)
        }, in_zone)

        detections.append({
            'bbox': (x,y,w,h), 'centroid': (cx,cy),
            'area': area, 'type': det_type,
            'level': level, 'reason': reason,
            'confidence': round(min(0.9, solidity), 2)
        })

    # Hough circles (mines)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1.2, 40,
                                param1=60, param2=35, minRadius=12, maxRadius=180)
    if circles is not None:
        for c in np.uint16(np.around(circles))[0]:
            x,y,r = int(c[0]), int(c[1]), int(c[2])
            in_zone = _in_zone((x-r,y-r,r*2,r*2), zone)
            detections.append({
                'bbox': (x-r, y-r, r*2, r*2), 'centroid': (x,y),
                'area': np.pi*r*r, 'type': 'circular_threat',
                'level': 'CRITICAL', 'reason': 'Hough circle — mine candidate',
                'confidence': 0.75
            })

    return detections

def _in_zone(bbox, zone):
    if zone is None:
        return False
    x,y,w,h = bbox
    zx1,zy1,zx2,zy2 = zone
    return not (x+w < zx1 or x > zx2 or y+h < zy1 or y > zy2)

def annotate(frame, detections, zone=None):
    out = frame.copy()
    if zone:
        x1,y1,x2,y2 = zone
        cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,255), 2)
        cv2.putText(out, "RESTRICTED ZONE", (x1+4,y1+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)
    for det in detections:
        x,y,w,h = det['bbox']
        color    = THREAT_COLORS.get(det['level'], (180,180,180))
        conf     = det.get('confidence', 1.0)
        label    = f"[{det['level']}] {det['type']} {conf:.2f}"
        cv2.rectangle(out, (x,y), (x+w,y+h), color, 2)
        (lw,lh),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        cv2.rectangle(out, (x, y-lh-10), (x+lw+4, y), color, -1)
        cv2.putText(out, label, (x+2,y-4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 2)
        if 'centroid' in det:
            cv2.drawMarker(out, det['centroid'], color, cv2.MARKER_CROSS, 12, 2)
    # Timestamp
    ts = time.strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(out, ts, (10, out.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)
    return out

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 🌊 Underwater Naval Security System")
st.markdown("**Image Enhancement & Threat Detection Pipeline**")
st.divider()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pipeline Controls")

    st.markdown("### 🎨 Enhancement")
    depth_factor = st.slider("Red Channel Boost (depth)", 1.0, 2.5, 1.4, 0.1,
                             help="Higher = deeper water color restoration")
    clahe_clip   = st.slider("CLAHE Clip Limit", 1.0, 6.0, 3.0, 0.5,
                             help="Local contrast strength")
    gamma        = st.slider("Gamma (brightness)", 0.8, 2.0, 1.2, 0.05)
    sharpen      = st.slider("Sharpening Strength", 1.0, 2.5, 1.4, 0.1)

    st.divider()
    st.markdown("### 🔍 Detection")
    min_area = st.slider("Min Object Area (px²)", 100, 3000, 500, 100,
                         help="Smaller = detect tiny objects (more noise)")
    use_zone = st.checkbox("Enable Restricted Zone", value=False)
    zone = None
    if use_zone:
        st.caption("Zone defines a perimeter — objects inside get CRITICAL level")
        zx1 = st.number_input("Zone X1", 0, 2000, 100)
        zy1 = st.number_input("Zone Y1", 0, 2000, 100)
        zx2 = st.number_input("Zone X2", 0, 2000, 900)
        zy2 = st.number_input("Zone Y2", 0, 2000, 600)
        zone = (int(zx1), int(zy1), int(zx2), int(zy2))

    st.divider()
    st.markdown("### 📊 Display")
    show_compare = st.checkbox("Side-by-side comparison", value=True)

# ── Input tabs ─────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🖼️ Image", "🎬 Video"])

# ══ IMAGE TAB ══════════════════════════════════════════════════════════════════
with tab1:
    uploaded_img = st.file_uploader(
        "Upload an underwater image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="img_upload"
    )

    if uploaded_img:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Could not read image.")
        else:
            with st.spinner("Running enhancement & detection..."):
                enhanced   = full_enhance(frame, depth_factor, clahe_clip, gamma, sharpen)
                detections = detect_objects(enhanced, min_area, zone)
                annotated  = annotate(enhanced, detections, zone)

            # ── Metrics ───────────────────────────────────────────────────────
            counts = {}
            for d in detections:
                counts[d['level']] = counts.get(d['level'], 0) + 1

            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("🔴 CRITICAL", counts.get('CRITICAL', 0))
            col2.metric("🟠 HIGH",     counts.get('HIGH', 0))
            col3.metric("🟡 MEDIUM",   counts.get('MEDIUM', 0))
            col4.metric("🔵 LOW",      counts.get('LOW', 0))
            col5.metric("🟢 CLEAR",    counts.get('CLEAR', 0))

            st.divider()

            # ── Images ────────────────────────────────────────────────────────
            if show_compare:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**Original**")
                    st.image(bgr_to_rgb(frame), use_container_width=True)
                with c2:
                    st.markdown("**Enhanced**")
                    st.image(bgr_to_rgb(enhanced), use_container_width=True)
                with c3:
                    st.markdown("**Detected Threats**")
                    st.image(bgr_to_rgb(annotated), use_container_width=True)
            else:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Original**")
                    st.image(bgr_to_rgb(frame), use_container_width=True)
                with c2:
                    st.markdown("**Result**")
                    st.image(bgr_to_rgb(annotated), use_container_width=True)

            # ── Detection table ───────────────────────────────────────────────
            if detections:
                st.divider()
                st.markdown("### 🎯 Detection Results")
                for i, det in enumerate(detections):
                    color_cls = f"threat-{det['level'].lower()}"
                    with st.expander(f"Detection #{i+1} — [{det['level']}] {det['type']} | conf: {det['confidence']:.2f}"):
                        c1, c2, c3 = st.columns(3)
                        c1.write(f"**Type:** `{det['type']}`")
                        c2.write(f"**Bbox:** `{det['bbox']}`")
                        c3.write(f"**Area:** `{int(det['area'])} px²`")
                        st.markdown(f"<span class='{color_cls}'>⚠️ {det['reason']}</span>",
                                    unsafe_allow_html=True)
            else:
                st.info("No objects detected above threshold.")

            # ── Download ──────────────────────────────────────────────────────
            st.divider()
            _, encoded = cv2.imencode(".jpg", annotated)
            st.download_button(
                "⬇️ Download Annotated Image",
                data=encoded.tobytes(),
                file_name="annotated_output.jpg",
                mime="image/jpeg"
            )

    else:
        st.info("👆 Upload an underwater image to begin.")
        st.markdown("""
        **What this pipeline does:**
        - 🎨 **Color correction** — restores red channel lost in deep water
        - 🔆 **CLAHE** — local contrast enhancement
        - 🌫️ **Dehazing** — removes turbidity/scattering
        - 🔍 **Object detection** — contours, blobs, Hough circles
        - ⚠️ **Threat classification** — CRITICAL / HIGH / MEDIUM / LOW
        """)


# ══ VIDEO TAB ══════════════════════════════════════════════════════════════════
with tab2:
    uploaded_vid = st.file_uploader(
        "Upload an underwater video",
        type=["mp4", "avi", "mov", "mkv"],
        key="vid_upload"
    )

    if uploaded_vid:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())
        tfile.flush()
        video_path = tfile.name

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        st.markdown(f"**Video info:** {width}×{height} | {fps_src:.1f} fps | {total_frames} frames")

        col_a, col_b = st.columns(2)
        frame_step = col_a.slider("Process every N frames", 1, 10, 2,
                                  help="Higher = faster processing, fewer frames")
        max_frames = col_b.slider("Max frames to process", 10, min(500, total_frames), 60)

        if st.button("▶️ Run Pipeline on Video"):
            progress  = st.progress(0, text="Processing frames...")
            img_placeholder = st.empty()
            alert_log = []
            motion_bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=50, detectShadows=False)
            kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

            all_counts   = {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'CLEAR': 0}
            frame_idx    = 0
            processed    = 0
            output_frames = []

            while cap.isOpened() and processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % frame_step != 0:
                    continue

                # Enhancement
                enhanced = full_enhance(frame, depth_factor, clahe_clip, gamma, sharpen)

                # Motion detection
                fg = motion_bg.apply(enhanced)
                fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
                fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
                fg = cv2.dilate(fg, kernel, iterations=2)
                motion_cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                motion_dets = []
                for cnt in motion_cnts:
                    area = cv2.contourArea(cnt)
                    if area < min_area:
                        continue
                    x,y,w,h = cv2.boundingRect(cnt)
                    in_zone  = _in_zone((x,y,w,h), zone)
                    level, reason = classify_detection({'type':'motion','area':area,'confidence':0.7}, in_zone)
                    motion_dets.append({'bbox':(x,y,w,h),'area':area,'type':'motion',
                                        'level':level,'reason':reason,'confidence':0.7})

                # Object detection
                obj_dets = detect_objects(enhanced, min_area, zone)

                all_dets = motion_dets + obj_dets
                for d in all_dets:
                    all_counts[d['level']] = all_counts.get(d['level'], 0) + 1

                # Alerts
                for d in all_dets:
                    if d['level'] in ('CRITICAL', 'HIGH'):
                        alert_log.append({
                            'frame': frame_idx,
                            'level': d['level'],
                            'type': d['type'],
                            'reason': d['reason'],
                            'bbox': d['bbox']
                        })

                annotated = annotate(enhanced, all_dets, zone)

                # Show every 3rd processed frame in browser
                if processed % 3 == 0:
                    display = bgr_to_rgb(annotated)
                    img_placeholder.image(display, caption=f"Frame {frame_idx}", use_container_width=True)

                output_frames.append(annotated)
                processed += 1
                progress.progress(processed / max_frames, text=f"Frame {frame_idx}/{total_frames}")

            cap.release()
            progress.progress(1.0, text="Done!")

            # ── Summary metrics ───────────────────────────────────────────────
            st.divider()
            st.markdown("### 📊 Processing Summary")
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("🔴 CRITICAL", all_counts['CRITICAL'])
            c2.metric("🟠 HIGH",     all_counts['HIGH'])
            c3.metric("🟡 MEDIUM",   all_counts['MEDIUM'])
            c4.metric("🔵 LOW",      all_counts['LOW'])
            c5.metric("Total frames", processed)

            # ── Alert log ─────────────────────────────────────────────────────
            if alert_log:
                st.divider()
                st.markdown(f"### ⚠️ Alert Log ({len(alert_log)} alerts)")
                for alert in alert_log[-20:]:   # show last 20
                    lvl_cls = f"threat-{alert['level'].lower()}"
                    st.markdown(
                        f"<div class='alert-box'>"
                        f"<span class='{lvl_cls}'>[{alert['level']}]</span> "
                        f"Frame <b>{alert['frame']}</b> — {alert['type']} — {alert['reason']}"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                # Download alert log
                st.download_button(
                    "⬇️ Download Alert Log (JSON)",
                    data=json.dumps(alert_log, indent=2),
                    file_name="alerts.json",
                    mime="application/json"
                )

            # ── Save output video ─────────────────────────────────────────────
            if output_frames:
                st.divider()
                out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                h_out, w_out = output_frames[0].shape[:2]
                writer = cv2.VideoWriter(out_tmp.name,
                                         cv2.VideoWriter_fourcc(*'mp4v'),
                                         max(fps_src / frame_step, 10),
                                         (w_out, h_out))
                for f in output_frames:
                    writer.write(f)
                writer.release()

                with open(out_tmp.name, 'rb') as vf:
                    st.download_button(
                        "⬇️ Download Annotated Video",
                        data=vf.read(),
                        file_name="annotated_output.mp4",
                        mime="video/mp4"
                    )

        os.unlink(tfile.name)

    else:
        st.info("👆 Upload an underwater video to begin.")
        st.markdown("""
        **Video pipeline includes:**
        - Frame-by-frame enhancement
        - MOG2 background subtraction for motion detection
        - Object + contour + Hough circle detection per frame
        - Threat classification with alert logging
        - Downloadable annotated video + JSON alert log
        """)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:#4a6080;font-size:13px;'>"
    "Underwater Naval Security System · Built with OpenCV + Streamlit"
    "</center>",
    unsafe_allow_html=True
)
