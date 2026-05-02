# Sports Analytics Pipeline Improvements

## Problem

The current pipeline produces inaccurate player counts and wrong team assignments:
- YOLOv8 nano misses players and detects non-players (refs, coaches, spectators)
- Single dominant color extraction via KMeans is noisy
- No filtering or temporal smoothing, causing wild frame-to-frame swings
- Team A/B assignment is arbitrary and inconsistent

## Design

### 1. Detection Improvements

- **Model upgrade**: `yolov8n.pt` -> `yolov8s.pt` (small model, better accuracy, still fast)
- **Post-detection filtering**:
  - Minimum bounding box height: 30px (reject distant noise)
  - Aspect ratio: width/height between 0.15 and 0.7 (players are tall and narrow)
  - Confidence threshold raised from 0.5 to 0.55

### 2. Team Classification Improvements

- **Color histogram extraction**: Replace single dominant color (KMeans on pixels) with a normalized 2D HSV histogram over the upper 40% of the bounding box (jersey region)
  - H channel: 16 bins (0-180)
  - S channel: 8 bins (0-255)
  - V channel excluded (lighting invariance)
  - Histogram normalized to sum to 1.0
- **Feature vector**: Flatten 2D histogram into 128-dimensional vector per detection
- **Global KMeans**: Cluster all 128-dim feature vectors across all frames into 2 teams (same two-pass architecture)
- **Consistent labeling**: Cluster with more total detections = Team A (label 0)

### 3. Temporal Smoothing

- 5-frame rolling average applied to team counts (raw counts preserved)
- Smoothed values rounded to nearest integer

### 4. Output Format

**CSV columns** (`frame_stats.csv`):
- `frame_number`, `timestamp` (unchanged)
- `team_a_count`, `team_b_count`, `total_players` (raw, unchanged)
- `team_a_smoothed`, `team_b_smoothed`, `total_smoothed` (new)

**Summary file** (`summary.txt`):
- Total frames processed, video duration
- Per-team: avg, min, max, std dev of smoothed counts
- Time ranges where team distribution shifts significantly (>30% ratio change over 2 seconds)

**Annotated video** (`annotated_video.mp4`):
- Overlay displays smoothed counts instead of raw

### 5. Files Changed

- `sports_analytics/pipeline.py` — update `detect_players` (filtering, model), replace `extract_jersey_color` with histogram version, update `annotate_frame` for smoothed counts
- `sports_analytics/main.py` — add smoothing logic, summary generation, updated CSV columns
- `sports_analytics/tests/test_pipeline.py` — update tests for new function signatures and behavior
- `sports_analytics/requirements.txt` — ensure dependencies are correct
