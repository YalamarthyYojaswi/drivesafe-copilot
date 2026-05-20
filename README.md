# 🚗 DriveSafe Copilot

An end-to-end multimodal AI pipeline for autonomous driving safety analysis. Upload a dashcam video and get real-time object detection, semantic segmentation, risk scoring, and a natural language safety report — all powered by state-of-the-art vision and language models.

🔗 **[Live Demo on HuggingFace Spaces](https://huggingface.co/spaces/Yojaswi/drivesafe-copilot)**

---

## 🎯 What it Does

1. **Object Detection** — YOLOv8n detects vehicles, pedestrians, traffic signs, and other hazards frame-by-frame
2. **Semantic Segmentation** — SegFormer-b0 (fine-tuned on Cityscapes) segments road, sidewalk, sky, vegetation, and 16 other scene classes
3. **Risk Scoring** — A custom scoring algorithm fuses detection + segmentation outputs into a 0–100 risk score per frame
4. **AI Safety Report** — LLaMA 3.3 70B (via Groq) generates a structured 5-section safety report with hazard identification, scene analysis, and driving recommendations
5. **Interactive Dashboard** — Plotly timeline showing risk scores across the entire video

---

## 🏗️ Architecture

```
Dashcam Video
     │
     ▼
Frame Sampling (every N frames)
     │
     ├──────────────────────────────┐
     ▼                              ▼
YOLOv8n Detection           SegFormer-b0 Segmentation
(objects + bounding boxes)  (pixel-level scene parsing)
     │                              │
     └──────────┬───────────────────┘
                ▼
        Risk Score Engine
        (0–100 per frame)
                │
                ▼
        Groq LLaMA 3.3 70B
        (Natural Language Report)
                │
                ▼
        Gradio Dashboard
        (Annotated frames + Timeline + Report)
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8n (Ultralytics) |
| Semantic Segmentation | SegFormer-b0 (nvidia/segformer-b0-finetuned-cityscapes-512-1024) |
| Language Model | LLaMA 3.3 70B via Groq API |
| Risk Scoring | Custom fusion algorithm |
| Visualization | Plotly, OpenCV |
| UI | Gradio |
| Deployment | HuggingFace Spaces |

---

## 📊 Example Output

### YOLOv8 Detection (Highest Risk Frame)
- Bounding boxes around vehicles, pedestrians, traffic signs
- Red boxes = hazard objects, Green boxes = non-hazard

### SegFormer Segmentation
- Color-coded pixel-level scene understanding
- Road, vehicles, sky, vegetation, pedestrians segmented

### Risk Timeline
- Interactive bar chart showing risk score (0–100) across video timestamps
- Red/orange/green color coding by risk level

### AI Safety Report Sections
1. **Executive Summary**
2. **Key Hazards Identified**
3. **Scene Analysis**
4. **Risk Assessment**
5. **Recommendations for Safe Driving**

---

## 🚀 Run Locally

```bash
git clone https://github.com/YalamarthyYojaswi/drivesafe-copilot.git
cd drivesafe-copilot
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```

Run:
```bash
python app.py
```

---

## 📦 Requirements

```
gradio
transformers
torch
pillow
groq
python-dotenv
opencv-python
ultralytics
numpy
plotly
```

---

## 🔑 API Keys

- **Groq API** (free): https://console.groq.com — used for LLaMA 3.3 70B inference

---

## 💡 Key Design Decisions

- **Frame sampling** — Processing every N frames instead of every frame makes the pipeline CPU-friendly without sacrificing analysis quality
- **Risk fusion** — Combining object detection (what's there) with segmentation (where things are) gives more robust risk estimates than either alone
- **Highest-risk frame visualization** — Showing the most dangerous frame gives users immediate insight into the worst moment in the video

---

## 🗂️ Related Projects

- [Multimodal Driving Scene Q&A](https://github.com/YalamarthyYojaswi/driving-scene-qa) — CLIP + LLaMA for image-level scene understanding
- [RAG Research Assistant](https://github.com/YalamarthyYojaswi/rag-research-assistant) — Question answering over CV/ML research papers
- [Adverse-Condition Road Segmentation](https://github.com/YalamarthyYojaswi) — SegFormer fine-tuned on ACDC fog dataset

---

## 👤 Author

**Yojaswi Yalamarthy**
M.Sc. Data Science and AI — Saarland University
[LinkedIn](https://linkedin.com/in/yojaswi-yalamarthy) | [GitHub](https://github.com/YalamarthyYojaswi)
