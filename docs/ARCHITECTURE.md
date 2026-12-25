# FootVision AI — System Architecture

## 1. Streaming Data Flow

```text
Video File (MP4/AVI/MOV/MKV)
   │
   ▼
VideoReader (frame-by-frame generator, configurable sample_stride & resize)
   │
   ▼
FootballDetector (YOLO11: person + sports ball, size & confidence filtering)
   │
   ▼
PlayerTracker (ByteTrack: Kalman filter + IoU association -> persistent track_id)
   │
   ▼
TeamClassifier (Upper-torso HSV green masking + K-Means k=2 + track voting + manual override)
   │
   ▼
PitchCalibration (Optional 4-point Homography -> 105m x 68m FIFA coordinates)
   │
   ├──▶ VideoWriter (Annotated MP4 with ellipses, IDs, team colors, ball marker, HUD)
   ├──▶ Player Analytics (Distance, speed, trajectories, Gaussian 2D heatmaps)
   ├──▶ Possession Engine (Closest player to ball + occlusion uncertainty reporting)
   └──▶ CSV / JSON / Markdown Exports + Streamlit Dashboard
```

## 2. Memory & Performance Considerations

- **Constant-Memory Streaming**: `VideoReader` yields one `FramePacket` at a time via `cv2.VideoCapture.read()`, avoiding loading multi-gigabyte 90-minute match recordings into RAM.
- **Frame Sampling (`sample_stride`)**: Processing every 2nd or 3rd frame reduces CPU inference time proportionally while preserving smooth ByteTrack association (effective FPS is passed to ByteTrack).
- **CPU & GPU Support**: `FootballDetector` auto-detects CUDA (`cuda:0`) when available and falls back cleanly to CPU.

## 3. Known Limitations

1. **ID Switches (ByteTrack)**: Pure motion/IoU tracking can swap IDs when two players cross paths while occluded.
2. **Static Homography Assumption**: Manual 4-point homography assumes a fixed camera angle for the analyzed clip; broadcast pan/tilt/zoom shots would require per-frame keypoint homography.
3. **Ball Visibility**: Fast motion blur or occlusion by players reduces ball detection rate; `PossessionSummary.uncertainty_note` surfaces this directly in the UI and exported reports.
