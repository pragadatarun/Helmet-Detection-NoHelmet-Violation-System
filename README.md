# Helmet Detection & NoHelmet Violation Detection System

An AI-powered computer vision web application built with **YOLO11n**, **OpenCV**, **SQLite**, and **Streamlit** to detect motorcycle **Helmet** and **NoHelmet** violations from uploaded traffic videos, generate H.264 annotated MP4 outputs, save deduplicated violation evidence snapshots, and export CSV reports.

---

## 1. Key Features

- **YOLO11n Two-Class Detection (`models/helmet_yolo11n.pt`):** Single-stage `640x640` CPU inference classifying `Helmet` (Class `0`, green box) and `NoHelmet` (Class `1`, red box) with confidence scores (`conf >= 0.35`).
- **Annotated Video Output & H.264 Playback:** Draws color-coded bounding boxes and a live top HUD (`DETECTIONS`, `HELMET`, `NOHELMET`, `EVENTS SAVED`) and transcodes output MP4 clips to browser-playable H.264 via `ffmpeg`.
- **Event-Level Duplicate Prevention (`HelmetEventTracker`):** Associates continuous `NoHelmet` detections across frames using velocity-predicted IoU (`>= 0.20`) and normalized centroid distance (`<= 0.65`) with an occlusion grace window (`grace_period_frames: 20`, `min_event_frames: 2`), saving one representative original + annotated snapshot per continuous violation event.
- **SQLite Persistence & Officer Review:** Stores session metrics (`sessions` table) and violation event snapshots (`violations` table) in SQLite, supporting officer review status updates and notes.
- **4-Page Streamlit Dashboard (`frontend/app.py`):**
  1. **Home Dashboard** — Detection KPIs, Altair charts, and recent processing sessions.
  2. **Analyze Video** — Upload `.mp4/.avi/.mov/.mkv` traffic clips, select Balanced (`stride=1`) or Fast Preview (`stride=3`), monitor live FPS/ETA, and preview/download the annotated MP4.
  3. **NoHelmet Evidence** — Filter captured snapshots by session, status, or confidence and update officer review status.
  4. **Reports** — Session analytics, date-wise summaries, output video downloads, and one-click CSV exports.

---

## 2. Technology Stack

- **Language & Runtime:** Python 3.13 (CPU-only PyTorch `2.14.0+cpu`)
- **Object Detection:** Ultralytics YOLO (`8.4.142`, custom fine-tuned `YOLO11n`)
- **Video & Image Processing:** OpenCV (`opencv-python-headless`), `imageio-ffmpeg` / `ffmpeg`, NumPy
- **Frontend UI & Visualization:** Streamlit (`1.63.0`), Altair
- **Database & Reports:** SQLite3, Pandas (`2.3.3`), PyYAML (`6.0.3`)
- **Testing:** Pytest (`9.2.0`)

---

## 3. Repository Structure

```text
Helmet-Detection-NoHelmet-Violation-System/
├── .streamlit/config.toml           # Streamlit dark navy & cyan theme
├── packages.txt                     # Linux system packages (ffmpeg, libgl1, libglib2.0-0)
├── requirements.txt                 # Root dependencies for Streamlit Community Cloud
├── README.md
├── backend/
│   ├── app.py                       # Launcher forwarding to frontend/app.py
│   ├── config.yaml                  # Master model, tracker & storage configuration
│   ├── requirements.txt             # Backend dependency reference
│   ├── detection/
│   │   └── helmet_detector.py       # YOLO11n CPU detector (0: Helmet, 1: NoHelmet)
│   ├── processing/
│   │   ├── event_tracker.py         # IoU + centroid event tracker for duplicate suppression
│   │   ├── frame_processor.py       # Frame inference, boxes, HUD & event capture
│   │   └── video_processor.py       # OpenCV video loop, annotated MP4 & SQLite totals
│   ├── evidence/
│   │   └── evidence_manager.py      # Saves paired original/ & annotated/ JPG snapshots
│   ├── database/
│   │   ├── db_manager.py            # Thread-safe SQLite CRUD & date-wise summaries
│   │   └── schema.sql               # sessions & violations SQLite schema
│   ├── reports/
│   │   └── csv_exporter.py          # Violations & sessions CSV export
│   ├── scripts/
│   │   └── check_environment.py     # Environment & model verifier
│   └── utils/                       # Drawing helpers, timestamps & rotating logger
├── frontend/
│   ├── app.py                       # Streamlit entrypoint (4-page st.navigation)
│   ├── assets/logo.svg
│   ├── styles/main.css
│   └── components/ & pages/         # Home, Analyze Video, NoHelmet Evidence, Reports
├── models/
│   └── helmet_yolo11n.pt            # Trained YOLO11n weights (5.19 MiB)
├── reports/                         # Evaluation metrics, curves & verification reports
└── tests/                           # Backend & Streamlit AppTest suite
```

---

## 4. Model & Evaluation Summary

- **Active Model:** `models/helmet_yolo11n.pt` (YOLO11n, `100` fused layers, `2,582,542` parameters, `6.4` GFLOPs)
- **Classes:** `0: Helmet`, `1: NoHelmet`
- **Dataset:** Cleaned EdgeVision Motorcycle Helmet dataset (`3,058` train, `358` val, `238` untouched test images / `446` instances)
- **Untouched Test Metrics (`imgsz=640`):**
  - **Precision:** `89.81%` | **Recall:** `86.69%` | **F1-Score:** `88.22%`
  - **mAP@50:** `90.38%` | **mAP@50-95:** `60.63%`

---

## 5. Running Locally

```bash
pip install -r requirements.txt
streamlit run frontend/app.py
```

### Deploying on Streamlit Community Cloud

- **Repository:** `pragadatarun/Helmet-Detection-NoHelmet-Violation-System`
- **Branch:** `main`
- **Main file path:** `frontend/app.py`

---

## 6. Known Limitations

- **Uploaded Video Scope:** Processes uploaded or sample traffic video files rather than live RTSP CCTV streams, ANPR number-plate recognition, red-light detection, or automatic e-challans.
- **Frame-Level Counts & Local Event IDs:** Dashboard detection totals are frame-level counts; `event_id` is a local 2D head-box trajectory association within a session rather than unique-rider ReID.
- **Distant Small Heads & Non-Rider Caps:** Tiny distant heads (`bh < 0.08`) have lower recall (`73.1%`), and without a motorcycle detector stage, roadside caps/hoodies can occasionally trigger false positives.
