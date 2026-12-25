# ⚽ FootVision AI — AI-Powered Football Match Analytics System

**FootVision AI** is a modular, end-to-end computer vision and sports analytics platform built with **Python**, **YOLO11**, **ByteTrack**, **Scikit-Learn K-Means**, **OpenCV Homography**, **Plotly**, and **Streamlit**.

Designed for full match recordings as well as short tactical clips, it streams video frame-by-frame (without loading the entire video into RAM) to detect players and the ball, maintain persistent tracking IDs, classify teams by jersey color, map coordinates onto a 2D FIFA pitch, estimate ball possession with explicit uncertainty reporting, and export CSV/Markdown/JSON scouting reports.

---

## Key Features

- **Streaming Video Processing (`video_processing/`)**: Supports `.mp4`, `.avi`, `.mov`, `.mkv` with configurable frame sampling (`sample_stride`), optional downscaling, progress callbacks, and annotated video export.
- **YOLO11 Object Detection (`detection/`)**: Detects football players (`person`) and the match ball (`sports ball`), filters implausible ball false positives, displays confidence scores, and exports detections to CSV.
- **ByteTrack Multi-Object Tracking (`tracking/`)**: Assigns persistent tracking IDs across frames, handles short occlusions via `lost_track_buffer`, and logs track lifecycle diagnostics.
- **Team Classification (`classification/`)**: Extracts upper-torso jersey colors while masking out green pitch pixels in HSV space, clusters players into two teams using K-Means (`k=2`), stabilizes labels via per-track majority voting, and supports **manual team overrides** in the dashboard.
- **2D Pitch Mapping & Homography (`visualization/pitch.py`)**: Projects player foot-points onto a 105m × 68m FIFA pitch via manual 4-point homography calibration, clearly separating **calibrated physical metrics (m, m/s, km/h)** from **uncalibrated pixel estimates (px, px/s)**.
- **Player & Possession Analytics (`analytics/`)**: Computes distance travelled, average/peak speed, movement trajectories, Gaussian-smoothed spatial heatmaps, and closest-player ball possession with explicit occlusion/uncertainty reporting.
- **Dark Sports-Analytics Dashboard (`app.py`)**: 9-page Streamlit UI covering Home, Video Upload, Match Processing, Player Detection, Player Tracking, Team Analysis, Player Heatmaps, Pitch Visualization, and Match Statistics & Exports.

---

## Project Structure

```text
FootVision-AI/
├── app.py                     # Streamlit multi-page dashboard
├── config.py                  # Centralized configuration & dark theme palette
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── detection/                 # YOLO11 player & ball detector + CSV export
├── tracking/                  # ByteTrack tracker & lifecycle diagnostics
├── classification/            # HSV-masked jersey K-Means + manual override
├── analytics/                 # Kinematics, heatmaps, possession & pipeline
├── visualization/             # Frame annotator, 2D FIFA pitch, Plotly charts
├── video_processing/          # Streaming VideoReader & VideoWriter
├── utils/                     # Synthetic match clip generator & report exports
├── tests/                     # Automated pytest suite
├── sample_videos/             # Input / sample match clips
├── outputs/                   # Annotated videos, CSVs, and reports
└── docs/                      # Architecture & technical notes
```

---

## Quick Start (Windows PowerShell)

```powershell
cd FootVision-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Technical Limitations & Design Transparency

- **ByteTrack ID Switches**: In crowded penalty-box scenes, corners, or prolonged occlusions exceeding `lost_track_buffer`, ByteTrack may assign a new ID or swap IDs between nearby players.
- **Calibrated vs. Uncalibrated Metrics**: Physical speed (`m/s`, `km/h`) and distance (`m`) require 4-point homography calibration on a static/pan-aligned camera. Without calibration, FootVision AI explicitly reports pixel-space estimates (`px`, `px/s`).
- **Ball Occlusion Uncertainty**: Footballs are small and frequently occluded; possession charts always display the ball detection rate and occluded frame count alongside team percentages.
