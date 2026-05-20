import os
import cv2
import tempfile
import numpy as np
import gradio as gr
from PIL import Image
from groq import Groq
from dotenv import load_dotenv
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import torch
import torch.nn.functional as F
import plotly.graph_objects as go
from plotly.subplots import make_subplots

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Load Models ───────────────────────────────────────────────────────────────
print("Loading YOLOv8...")
yolo_model = YOLO("yolov8n.pt")
print("YOLOv8 loaded!")

print("Loading SegFormer...")
seg_extractor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
seg_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
seg_model.eval()
print("SegFormer loaded!")

# Cityscapes label colors for visualization
CITYSCAPES_COLORS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
    (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32),
]

CITYSCAPES_LABELS = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]

# Safety-critical objects to flag
HAZARD_CLASSES = {"person", "bicycle", "motorcycle", "car", "truck", "bus",
                   "traffic light", "stop sign", "dog", "cat"}

def run_yolo(frame: np.ndarray) -> tuple:
    """Run YOLOv8 detection on a frame."""
    results = yolo_model(frame, verbose=False)[0]
    detections = []
    annotated = frame.copy()

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = yolo_model.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        is_hazard = cls_name in HAZARD_CLASSES
        color = (0, 0, 255) if is_hazard else (0, 255, 0)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(annotated, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        detections.append({
            "class": cls_name,
            "confidence": conf,
            "is_hazard": is_hazard,
            "bbox": [x1, y1, x2, y2]
        })

    return detections, annotated

def run_segformer(frame: np.ndarray) -> tuple:
    """Run SegFormer segmentation on a frame."""
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = seg_extractor(images=pil_image, return_tensors="pt")

    with torch.no_grad():
        outputs = seg_model(**inputs)

    logits = outputs.logits
    upsampled = F.interpolate(logits, size=pil_image.size[::-1],
                               mode="bilinear", align_corners=False)
    seg_map = upsampled.argmax(dim=1)[0].cpu().numpy()

    # Colorize
    colored = np.zeros((*seg_map.shape, 3), dtype=np.uint8)
    label_counts = {}
    for label_id, color in enumerate(CITYSCAPES_COLORS):
        mask = seg_map == label_id
        colored[mask] = color
        count = int(mask.sum())
        if count > 500 and label_id < len(CITYSCAPES_LABELS):
            label_counts[CITYSCAPES_LABELS[label_id]] = count

    # Blend with original
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(frame_rgb, 0.5, colored, 0.5, 0)

    return label_counts, blended

def compute_risk_score(detections: list, label_counts: dict) -> tuple:
    """Compute a 0-100 risk score from detections and segmentation."""
    score = 0
    reasons = []

    # Hazard objects found
    hazards = [d for d in detections if d["is_hazard"]]
    if hazards:
        score += min(40, len(hazards) * 10)
        hazard_names = list(set(d["class"] for d in hazards))
        reasons.append(f"Detected hazard objects: {', '.join(hazard_names)}")

    # High confidence hazards
    high_conf_hazards = [d for d in hazards if d["confidence"] > 0.7]
    if high_conf_hazards:
        score += 10
        reasons.append(f"{len(high_conf_hazards)} high-confidence hazard detections")

    # Segmentation-based risks
    total_pixels = sum(label_counts.values()) or 1
    road_ratio = label_counts.get("road", 0) / total_pixels

    if road_ratio < 0.2:
        score += 20
        reasons.append("Low road visibility in scene")

    if label_counts.get("person", 0) > 1000:
        score += 15
        reasons.append("Pedestrians detected in scene")

    if label_counts.get("sky", 0) / total_pixels > 0.4:
        score += 5
        reasons.append("Possible hill or elevated road")

    score = min(100, score)

    if score < 30:
        level = "LOW"
        color = "green"
    elif score < 60:
        level = "MEDIUM"
        color = "orange"
    else:
        level = "HIGH"
        color = "red"

    return score, level, color, reasons

def analyze_video(video_path: str, sample_rate: int = 10) -> tuple:
    """Sample frames from video, run YOLO + SegFormer, collect stats."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_results = []
    annotated_frames = []
    seg_frames = []
    frame_idx = 0

    print(f"Processing video: {total_frames} frames at {fps:.1f} FPS")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_rate == 0:
            # Resize for speed
            frame_small = cv2.resize(frame, (640, 360))

            detections, annotated = run_yolo(frame_small)
            label_counts, seg_vis = run_segformer(frame_small)
            risk_score, risk_level, risk_color, risk_reasons = compute_risk_score(detections, label_counts)

            frame_results.append({
                "frame_idx": frame_idx,
                "timestamp": frame_idx / fps if fps > 0 else frame_idx,
                "detections": detections,
                "label_counts": label_counts,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "risk_reasons": risk_reasons,
            })

            annotated_frames.append(annotated)
            seg_frames.append(seg_vis)

        frame_idx += 1

    cap.release()
    return frame_results, annotated_frames, seg_frames, fps

def build_report_prompt(frame_results: list, fps: float) -> str:
    """Build a concise summary for the LLM."""
    total_frames = len(frame_results)
    avg_risk = np.mean([f["risk_score"] for f in frame_results])
    max_risk = max([f["risk_score"] for f in frame_results])
    max_risk_frame = max(frame_results, key=lambda x: x["risk_score"])

    # Aggregate detections
    all_detections = {}
    for f in frame_results:
        for d in f["detections"]:
            cls = d["class"]
            all_detections[cls] = all_detections.get(cls, 0) + 1

    # Aggregate segments
    all_segments = {}
    for f in frame_results:
        for label, count in f["label_counts"].items():
            all_segments[label] = all_segments.get(label, 0) + count

    top_objects = sorted(all_detections.items(), key=lambda x: x[1], reverse=True)[:8]
    top_segments = sorted(all_segments.items(), key=lambda x: x[1], reverse=True)[:6]
    high_risk_frames = [f for f in frame_results if f["risk_level"] == "HIGH"]

    prompt = f"""You are an autonomous driving safety analyst. Analyze this driving scene data and generate a professional safety report.

VIDEO ANALYSIS SUMMARY:
- Frames analyzed: {total_frames}
- Average risk score: {avg_risk:.1f}/100
- Peak risk score: {max_risk}/100 at timestamp {max_risk_frame['timestamp']:.1f}s
- High-risk moments: {len(high_risk_frames)} frames

DETECTED OBJECTS (YOLOv8):
{chr(10).join([f"  - {cls}: {count} detections" for cls, count in top_objects])}

SCENE COMPOSITION (SegFormer):
{chr(10).join([f"  - {label}" for label, _ in top_segments])}

HIGH RISK MOMENTS:
{chr(10).join([f"  - At {f['timestamp']:.1f}s: {', '.join(f['risk_reasons'])}" for f in high_risk_frames[:5]])}

Generate a structured safety report with these sections:
1. **Executive Summary** (2-3 sentences)
2. **Key Hazards Identified** (bullet points)
3. **Scene Analysis** (road conditions, traffic, environment)
4. **Risk Assessment** (overall rating and justification)
5. **Recommendations for Safe Driving** (3-5 actionable points)

Be specific, technical, and safety-focused."""

    return prompt

def generate_llm_report(frame_results: list, fps: float) -> str:
    """Generate natural language report using Groq LLM."""
    prompt = build_report_prompt(frame_results, fps)

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an expert autonomous driving safety analyst. Generate clear, structured, professional safety reports."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1024,
        temperature=0.2,
    )
    return response.choices[0].message.content

def build_risk_chart(frame_results: list) -> go.Figure:
    """Build an interactive Plotly risk score timeline."""
    timestamps = [f["timestamp"] for f in frame_results]
    risk_scores = [f["risk_score"] for f in frame_results]
    risk_levels = [f["risk_level"] for f in frame_results]

    colors = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}
    bar_colors = [colors[lvl] for lvl in risk_levels]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=timestamps,
        y=risk_scores,
        marker_color=bar_colors,
        name="Risk Score",
        hovertemplate="Time: %{x:.1f}s<br>Risk: %{y}/100<extra></extra>"
    ))

    fig.add_hline(y=60, line_dash="dash", line_color="red",
                  annotation_text="High Risk Threshold")
    fig.add_hline(y=30, line_dash="dash", line_color="orange",
                  annotation_text="Medium Risk Threshold")

    fig.update_layout(
        title="Risk Score Timeline",
        xaxis_title="Timestamp (seconds)",
        yaxis_title="Risk Score (0-100)",
        yaxis_range=[0, 100],
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font_color="white",
        height=300,
    )
    return fig

def process_video(video_file, sample_rate_slider):
    """Main processing pipeline."""
    if video_file is None:
        return None, None, None, "Please upload a video file.", None

    yield None, None, None, "⏳ Analyzing video frames with YOLOv8 + SegFormer...", None

    try:
        frame_results, annotated_frames, seg_frames, fps = analyze_video(
            video_file, sample_rate=int(sample_rate_slider)
        )

        if not frame_results:
            yield None, None, None, "❌ Could not process video. Try a different file.", None
            return

        yield None, None, None, "🤖 Generating AI safety report with LLaMA 3.3 70B...", None

        report = generate_llm_report(frame_results, fps)
        risk_chart = build_risk_chart(frame_results)

        # Save annotated frame (highest risk)
        max_risk_idx = max(range(len(frame_results)),
                           key=lambda i: frame_results[i]["risk_score"])

        annotated_img = Image.fromarray(cv2.cvtColor(annotated_frames[max_risk_idx], cv2.COLOR_BGR2RGB))
        seg_img = Image.fromarray(seg_frames[max_risk_idx])

        avg_risk = np.mean([f["risk_score"] for f in frame_results])
        max_risk = max([f["risk_score"] for f in frame_results])
        total_hazards = sum(len(f["detections"]) for f in frame_results if f["detections"])

        stats = f"""📊 **Analysis Complete**
- Frames analyzed: {len(frame_results)}
- Average risk score: {avg_risk:.1f}/100
- Peak risk score: {max_risk}/100
- Total hazard detections: {total_hazards}
- High-risk moments: {len([f for f in frame_results if f['risk_level'] == 'HIGH'])}"""

        yield annotated_img, seg_img, risk_chart, stats, report

    except Exception as e:
        yield None, None, None, f"❌ Error: {str(e)}", None

# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="🚗 DriveSafe Copilot") as demo:

    gr.HTML("""
    <div style="text-align:center; padding:20px;">
        <h1>🚗 DriveSafe Copilot</h1>
        <p>Upload a dashcam video for AI-powered safety analysis.<br>
        Powered by <b>YOLOv8</b> (detection) + <b>SegFormer</b> (segmentation) + <b>LLaMA 3.3 70B</b> (reasoning).</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📹 Upload Dashcam Video")
            video_input = gr.Video(label="Upload Video (MP4, AVI, MOV)")
            sample_rate = gr.Slider(
                minimum=5, maximum=30, value=10, step=5,
                label="Sample every N frames (higher = faster, less detail)"
            )
            analyze_btn = gr.Button("🔍 Analyze Video", variant="primary", size="lg")

            gr.Markdown("""
            ### ℹ️ How it works
            1. **YOLOv8** detects objects frame by frame
            2. **SegFormer** segments the road scene
            3. Risk score computed from both models
            4. **LLaMA 3.3 70B** generates a full safety report
            """)

        with gr.Column(scale=2):
            status_box = gr.Markdown("Upload a video and click Analyze to begin.")
            with gr.Row():
                annotated_output = gr.Image(label="🎯 YOLOv8 Detection (Highest Risk Frame)")
                seg_output = gr.Image(label="🎨 SegFormer Segmentation (Highest Risk Frame)")
            risk_chart_output = gr.Plot(label="📈 Risk Score Timeline")

    gr.Markdown("### 📋 AI Safety Report")
    report_output = gr.Markdown("Report will appear here after analysis...")

    analyze_btn.click(
        fn=process_video,
        inputs=[video_input, sample_rate],
        outputs=[annotated_output, seg_output, risk_chart_output, status_box, report_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)
