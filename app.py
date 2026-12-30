import os
import tempfile
import time
from collections import Counter

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="TrafficVision Pro | Intelligent Road Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #08111f; color: #e8eef8; }
      [data-testid="stHeader"] { background: rgba(8,17,31,0.92); }
      [data-testid="stSidebar"] { background: #0d1929; border-right: 1px solid #1e3048; }
      [data-testid="stSidebar"] * { color: #e8eef8; }
      .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1450px; }
      .hero {
        padding: 26px 30px; border-radius: 22px; margin-bottom: 22px;
        background: linear-gradient(120deg, #102b43 0%, #123b50 52%, #15334d 100%);
        border: 1px solid #24516a;
      }
      .hero-kicker { color: #66e0d0; font-size: 12px; font-weight: 800; letter-spacing: 2px; }
      .hero h1 { color: #f4f8ff; font-size: 34px; line-height: 1.15; margin: 8px 0 7px; }
      .hero p { color: #b7c9dc; margin: 0; font-size: 15px; }
      .section-title { font-size: 19px; font-weight: 800; color: #eef5ff; margin: 18px 0 12px; }
      .metric-card {
        background: linear-gradient(145deg, #13243a, #102033);
        border: 1px solid #243b56; border-radius: 16px; padding: 17px 18px;
        min-height: 108px;
      }
      .metric-label { color: #9db1c8; font-size: 12px; font-weight: 700; letter-spacing: .5px; text-transform: uppercase; }
      .metric-value { color: #f3f7ff; font-size: 29px; font-weight: 800; margin-top: 7px; }
      .metric-note { color: #77d8cc; font-size: 11px; margin-top: 2px; }
      .info-panel {
        background: #101e30; border: 1px solid #243b56; border-radius: 16px;
        padding: 17px 19px; color: #c4d2e2;
      }
      .pill {
        display:inline-block; border:1px solid #286276; background:#102f3d;
        color:#78e5d5; padding:5px 10px; border-radius:30px;
        font-size:11px; font-weight:700; margin-right:6px;
      }
      div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg,#0e9f91,#0b7892); border:0;
        color:white; font-weight:800; border-radius:11px; min-height:46px;
      }
      div.stDownloadButton > button {
        border-radius:10px; border:1px solid #2b6370; color:#b9fff3;
        background:#102b3a; font-weight:700;
      }
      [data-testid="stMetric"] {
        background:#13243a; border:1px solid #243b56; padding:14px;
        border-radius:14px;
      }
      [data-testid="stMetricLabel"] { color:#a9bdd1; }
      [data-testid="stMetricValue"] { color:#f4f8ff; }
      .small-muted { color:#9db1c8; font-size:12px; }
      hr { border-color:#24364c; }
    </style>
    """,
    unsafe_allow_html=True,
)

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
CLASS_COLORS = {
    "Car": (65, 220, 150),
    "Motorcycle": (255, 190, 70),
    "Bus": (90, 170, 255),
    "Truck": (220, 120, 255),
}


# ------------------------------------------------------------
# Core computer-vision functions
# ------------------------------------------------------------
def detect_lanes(frame):
    """Return a lane-overlay frame and the number of detected lane segments."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 55, 155)

    mask = np.zeros_like(edges)
    roi = np.array(
        [[
            (int(w * 0.06), h),
            (int(w * 0.42), int(h * 0.58)),
            (int(w * 0.58), int(h * 0.58)),
            (int(w * 0.96), h),
        ]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, roi, 255)
    cropped = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped, 1, np.pi / 180, threshold=45,
        minLineLength=max(25, int(w * 0.045)), maxLineGap=70
    )

    left, right = [], []
    if lines is not None:
        for item in lines:
            x1, y1, x2, y2 = item[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / float(x2 - x1)
            if abs(slope) < 0.38 or abs(slope) > 3.2:
                continue
            if slope < 0 and x1 < w * 0.58 and x2 < w * 0.58:
                left.append((x1, y1, x2, y2))
            elif slope > 0 and x1 > w * 0.42 and x2 > w * 0.42:
                right.append((x1, y1, x2, y2))

    overlay = np.zeros_like(frame)
    lane_count = 0
    for group in (left, right):
        if not group:
            continue
        xs, ys = [], []
        for x1, y1, x2, y2 in group:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
        try:
            slope, intercept = np.polyfit(ys, xs, 1)
            y_bottom, y_top = h, int(h * 0.60)
            x_bottom = int(slope * y_bottom + intercept)
            x_top = int(slope * y_top + intercept)
            if -w * 0.2 < x_bottom < w * 1.2 and -w * 0.2 < x_top < w * 1.2:
                cv2.line(overlay, (x_bottom, y_bottom), (x_top, y_top), (40, 220, 255), 8)
                lane_count += 1
        except (ValueError, np.linalg.LinAlgError):
            pass

    result = cv2.addWeighted(frame, 1.0, overlay, 0.85, 0)
    return result, lane_count


@st.cache_resource(show_spinner="Loading vehicle detection model...")
def load_model():
    return YOLO("yolov8n.pt")


def process_video(input_path, output_path, model, confidence, image_size, max_width, progress_bar, status_box):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("The uploaded video could not be opened. Please try another MP4, MOV, AVI or MKV file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = total_frames / fps if total_frames else 0

    scale = min(1.0, max_width / max(source_w, 1))
    out_w = max(2, int(source_w * scale) // 2 * 2)
    out_h = max(2, int(source_h * scale) // 2 * 2)

    temp_avi = output_path + ".avi"
    writer = cv2.VideoWriter(
        temp_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (out_w, out_h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize the video writer.")

    seen_ids = set()
    class_counts = Counter()
    frame_rows = []
    processed = 0
    max_lane_lines = 0
    start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            lane_frame, lane_count = detect_lanes(frame)
            max_lane_lines = max(max_lane_lines, lane_count)

            results = model.track(
                lane_frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                imgsz=image_size,
                classes=list(VEHICLE_CLASSES.keys()),
                verbose=False,
            )
            result = results[0]
            current_frame_counts = Counter()

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                class_ids = boxes.cls.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)

                for box, class_id, track_id in zip(xyxy, class_ids, ids):
                    label = VEHICLE_CLASSES.get(int(class_id), "Vehicle")
                    current_frame_counts[label] += 1
                    if track_id >= 0:
                        key = (int(track_id), label)
                        if key not in seen_ids:
                            seen_ids.add(key)
                            class_counts[label] += 1
                    else:
                        # Fallback when the tracker does not assign an ID.
                        class_counts[label] += 1

                    x1, y1, x2, y2 = box.tolist()
                    color = CLASS_COLORS.get(label, (80, 220, 180))
                    cv2.rectangle(lane_frame, (x1, y1), (x2, y2), color, 2)
                    tag = f"{label} | ID {track_id}" if track_id >= 0 else label
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                    y_label = max(22, y1 - 8)
                    cv2.rectangle(lane_frame, (x1, y_label - th - 8), (x1 + tw + 8, y_label + 2), color, -1)
                    cv2.putText(lane_frame, tag, (x1 + 4, y_label - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (8, 17, 31), 2, cv2.LINE_AA)

            processed += 1
            frame_rows.append({
                "Frame": processed,
                "Time (seconds)": round(processed / fps, 2),
                "Cars in frame": current_frame_counts["Car"],
                "Motorcycles in frame": current_frame_counts["Motorcycle"],
                "Buses in frame": current_frame_counts["Bus"],
                "Trucks in frame": current_frame_counts["Truck"],
                "Lane boundaries detected": lane_count,
            })
            writer.write(lane_frame)

            if total_frames > 0 and processed % 3 == 0:
                progress_bar.progress(min(processed / total_frames, 1.0))
                status_box.caption(f"Analysing frame {processed:,} of {total_frames:,}…")

        if processed == 0:
            raise RuntimeError("No readable frames were found in this video.")
    finally:
        cap.release()
        writer.release()

    status_box.caption("Encoding the processed video for browser playback…")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    import subprocess
    command = [
        ffmpeg, "-y", "-i", temp_avi, "-vcodec", "libx264",
        "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-movflags", "+faststart", "-an", output_path
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    try:
        os.remove(temp_avi)
    except OSError:
        pass
    if completed.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("Video encoding failed. Please try a shorter or smaller video.")

    elapsed = time.time() - start
    total_unique = sum(class_counts.values())
    metrics = {
        "vehicles": total_unique,
        "class_counts": dict(class_counts),
        "frames": processed,
        "duration": duration if duration else processed / fps,
        "fps": fps,
        "width": out_w,
        "height": out_h,
        "elapsed": elapsed,
        "processing_fps": processed / elapsed if elapsed > 0 else 0,
        "max_lane_lines": max_lane_lines,
    }
    return metrics, pd.DataFrame(frame_rows)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚦 TrafficVision Pro")
    st.caption("Intelligent road-scene analytics")
    st.divider()
    st.markdown("### Analysis settings")
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05,
                           help="Higher confidence reduces weak detections but may miss distant vehicles.")
    image_size = st.select_slider("Model image size", options=[320, 416, 512, 640], value=416)
    max_width = st.select_slider("Processing width", options=[480, 640, 800, 960], value=640)
    st.divider()
    st.markdown("### Detection classes")
    st.markdown(
        '<span class="pill">Cars</span><span class="pill">Motorcycles</span>'
        '<span class="pill">Buses</span><span class="pill">Trucks</span>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("Powered by YOLOv8 + OpenCV")


# ------------------------------------------------------------
# Main dashboard
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">COMPUTER VISION • SMART MOBILITY</div>
      <h1>TrafficVision Pro</h1>
      <p>Turn road footage into clear vehicle insights with AI detection, object tracking and lane analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([1.35, 1])
with top_left:
    st.markdown("### Video analysis workspace")
    st.markdown('<div class="small-muted">Upload a road video to detect and track vehicles and highlight lane boundaries.</div>',
                unsafe_allow_html=True)
with top_right:
    st.markdown(
        '<div style="text-align:right;padding-top:8px;">'
        '<span class="pill">AI VEHICLE TRACKING</span><span class="pill">LANE DETECTION</span>'
        '<span class="pill">EXPORTABLE REPORT</span></div>',
        unsafe_allow_html=True,
    )

uploaded_file = st.file_uploader(
    "Choose a road video",
    type=["mp4", "mov", "avi", "mkv"],
    help="For the smoothest experience, start with a short video (around 10–30 seconds).",
)

if uploaded_file is not None:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="info-panel"><b>Selected file</b><br>{uploaded_file.name}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="info-panel"><b>File size</b><br>{file_size_mb:.1f} MB</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="info-panel"><b>Output</b><br>Annotated MP4 + CSV report</div>', unsafe_allow_html=True)

    with st.expander("Preview original video", expanded=False):
        st.video(uploaded_file)

    if file_size_mb > 180:
        st.warning("This file is quite large for a free cloud deployment. Try a shorter or compressed video under 180 MB.")

    if st.button("▶  Analyse road video", type="primary", use_container_width=True):
        st.session_state.pop("analysis_result", None)
        progress = st.progress(0.0)
        status = st.empty()
        try:
            with tempfile.TemporaryDirectory() as workdir:
                suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
                input_path = os.path.join(workdir, "input" + suffix)
                output_path = os.path.join(workdir, "trafficvision_processed.mp4")
                with open(input_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                model = load_model()
                metrics, frame_data = process_video(
                    input_path, output_path, model, confidence,
                    image_size, max_width, progress, status
                )
                with open(output_path, "rb") as f:
                    video_bytes = f.read()

            st.session_state["analysis_result"] = {
                "video": video_bytes,
                "metrics": metrics,
                "frame_data": frame_data,
                "filename": uploaded_file.name,
            }
            progress.progress(1.0)
            status.success("Analysis completed successfully.")
        except Exception as exc:
            status.error(f"Analysis could not be completed: {exc}")
            st.exception(exc)

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    metrics = result["metrics"]
    frame_data = result["frame_data"]

    st.divider()
    st.markdown('<div class="section-title">Analysis overview</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Unique vehicles", f'{metrics["vehicles"]:,}', "Tracked across the video")
    with m2:
        metric_card("Frames analysed", f'{metrics["frames"]:,}', "Video frames processed")
    with m3:
        metric_card("Lane boundaries", f'{metrics["max_lane_lines"]}', "Maximum visible in one frame")
    with m4:
        metric_card("Processing speed", f'{metrics["processing_fps"]:.1f}', "Frames per second")

    st.markdown('<div class="section-title">Processed road footage</div>', unsafe_allow_html=True)
    st.video(result["video"])
    st.download_button(
        "⬇ Download processed video (MP4)",
        data=result["video"],
        file_name="trafficvision_processed.mp4",
        mime="video/mp4",
        use_container_width=True,
    )

    st.markdown('<div class="section-title">Vehicle analytics</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.2])
    class_counts = metrics["class_counts"]
    with left:
        if class_counts and sum(class_counts.values()) > 0:
            chart_df = pd.DataFrame({
                "Vehicle type": list(class_counts.keys()),
                "Unique detections": list(class_counts.values()),
            }).set_index("Vehicle type")
            st.bar_chart(chart_df, height=260)
        else:
            st.info("No vehicles were confidently detected in this video. Try lowering the confidence setting.")
    with right:
        st.markdown('<div class="info-panel"><b>Vehicle breakdown</b></div>', unsafe_allow_html=True)
        breakdown = pd.DataFrame([
            {"Vehicle type": name, "Unique detections": class_counts.get(name, 0)}
            for name in ["Car", "Motorcycle", "Bus", "Truck"]
        ])
        st.dataframe(breakdown, hide_index=True, use_container_width=True)

    with st.expander("Frame-by-frame analysis", expanded=False):
        st.dataframe(frame_data, hide_index=True, use_container_width=True, height=300)

    csv_bytes = frame_data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download frame analytics (CSV)",
        data=csv_bytes,
        file_name="trafficvision_frame_analytics.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown('<div class="section-title">Processing details</div>', unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Video duration", f'{metrics["duration"]:.1f} sec')
    d2.metric("Source frame rate", f'{metrics["fps"]:.1f} FPS')
    d3.metric("Output resolution", f'{metrics["width"]} × {metrics["height"]}')
    d4.metric("Elapsed time", f'{metrics["elapsed"]:.1f} sec')

else:
    st.markdown(
        """
        <div class="info-panel" style="margin-top:22px;">
          <h3 style="color:#eef5ff;margin-top:0;">How it works</h3>
          <ol style="color:#b8c9dc;line-height:1.9;margin-bottom:0;">
            <li>Upload a road or traffic video.</li>
            <li>AI detects and tracks cars, motorcycles, buses and trucks.</li>
            <li>Computer vision highlights visible lane boundaries.</li>
            <li>Review the processed video and export analytics.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div style="text-align:center;color:#71869e;font-size:11px;margin-top:36px;">'
    'TRAFFICVISION PRO • AI-POWERED ROAD ANALYTICS • YOLOv8 + OPENCV'
    '</div>',
    unsafe_allow_html=True,
)
