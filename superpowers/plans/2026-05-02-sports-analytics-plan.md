# Sports Analytics Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI pipeline that processes soccer video, detects players with YOLOv8, classifies them into two teams by jersey color, outputs an annotated video and per-frame CSV stats.

**Architecture:** Two-pass single-script pipeline. Pass 1 runs YOLOv8 detection on every frame and extracts jersey colors. Pass 2 clusters all jersey colors into 2 teams via K-means, then re-processes frames to annotate with team labels and player counts.

**Tech Stack:** Python 3.10+, ultralytics (YOLOv8), opencv-python, scikit-learn, numpy, argparse

---

## File Structure

| File | Responsibility |
|------|---------------|
| `sports_analytics/pipeline.py` | Core functions: `detect_players()`, `extract_jersey_color()`, `classify_teams()`, `annotate_frame()` |
| `sports_analytics/main.py` | CLI entry point, two-pass orchestration, report generation |
| `sports_analytics/requirements.txt` | Dependencies |
| `sports_analytics/tests/test_pipeline.py` | Unit tests for pipeline functions |

---

### Task 1: Project scaffolding and dependencies

**Files:**
- Create: `sports_analytics/requirements.txt`
- Create: `sports_analytics/__init__.py`
- Create: `sports_analytics/tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
ultralytics>=8.0
opencv-python>=4.8
scikit-learn>=1.3
numpy>=1.24
pytest>=7.0
```

- [ ] **Step 2: Create package init files**

Create empty `sports_analytics/__init__.py` and `sports_analytics/tests/__init__.py`.

- [ ] **Step 3: Install dependencies**

Run: `pip install -r sports_analytics/requirements.txt`
Expected: All packages install successfully.

- [ ] **Step 4: Download sample video**

Run: `curl -L -o sports_analytics/sample.mp4 "https://storage.googleapis.com/ml6_senior_ml_engineer_challenge/sample.mp4"`
Expected: Video file downloaded to `sports_analytics/sample.mp4`.

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/requirements.txt sports_analytics/__init__.py sports_analytics/tests/__init__.py
git commit -m "feat: scaffold sports_analytics package with dependencies"
```

---

### Task 2: Player detection function

**Files:**
- Create: `sports_analytics/tests/test_pipeline.py`
- Create: `sports_analytics/pipeline.py`

- [ ] **Step 1: Write the failing test for detect_players**

```python
# sports_analytics/tests/test_pipeline.py
import numpy as np
from sports_analytics.pipeline import detect_players


def test_detect_players_returns_list_of_dicts():
    """detect_players should return a list of detections, each with bbox and confidence."""
    # Create a dummy frame (640x480 RGB)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    results = detect_players(frame)
    assert isinstance(results, list)
    # Each detection should be a dict with 'bbox' (x1,y1,x2,y2) and 'confidence'
    for det in results:
        assert "bbox" in det
        assert "confidence" in det
        assert len(det["bbox"]) == 4
        assert 0.0 <= det["confidence"] <= 1.0


def test_detect_players_filters_persons_only():
    """detect_players should only return detections for class 'person' (class 0)."""
    # We can't easily control YOLO output in a unit test, but we verify
    # the function runs without error on a blank frame and returns a list.
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = detect_players(frame)
    assert isinstance(results, list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py::test_detect_players_returns_list_of_dicts -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError`.

- [ ] **Step 3: Write detect_players implementation**

```python
# sports_analytics/pipeline.py
import numpy as np
from ultralytics import YOLO

# Load model once at module level
_model = None


def _get_model():
    global _model
    if _model is None:
        _model = YOLO("yolov8n.pt")  # nano model, auto-downloads on first use
    return _model


def detect_players(frame: np.ndarray, conf_threshold: float = 0.5) -> list[dict]:
    """Detect persons in a frame using YOLOv8.

    Returns list of dicts with keys:
        - bbox: (x1, y1, x2, y2) as ints
        - confidence: float 0-1
    """
    model = _get_model()
    results = model(frame, verbose=False)[0]
    detections = []
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == 0 and conf >= conf_threshold:  # class 0 = person
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "confidence": conf,
            })
    return detections
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py::test_detect_players_returns_list_of_dicts sports_analytics/tests/test_pipeline.py::test_detect_players_filters_persons_only -v`
Expected: Both PASS.

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: add detect_players using YOLOv8 with tests"
```

---

### Task 3: Jersey color extraction function

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py`

- [ ] **Step 1: Write the failing test for extract_jersey_color**

Append to `sports_analytics/tests/test_pipeline.py`:

```python
from sports_analytics.pipeline import extract_jersey_color


def test_extract_jersey_color_returns_hsv_tuple():
    """extract_jersey_color should return an (H, S, V) tuple."""
    # Create a frame with a known solid color region (blue jersey)
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Fill upper half (jersey region) with blue (BGR: 255, 0, 0)
    frame[0:100, :] = [255, 0, 0]
    bbox = (0, 0, 100, 200)
    color = extract_jersey_color(frame, bbox)
    assert isinstance(color, tuple)
    assert len(color) == 3
    # H should be around 120 for blue in OpenCV HSV (0-180 range)
    assert 100 <= color[0] <= 140


def test_extract_jersey_color_uses_upper_half():
    """extract_jersey_color should only analyze the upper 50% of the bbox (jersey area)."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Upper half: red (BGR: 0, 0, 255)
    frame[0:100, :] = [0, 0, 255]
    # Lower half: green (BGR: 0, 255, 0)
    frame[100:200, :] = [0, 255, 0]
    bbox = (0, 0, 100, 200)
    color = extract_jersey_color(frame, bbox)
    # Should detect red (H ~ 0 or ~170-180 in OpenCV HSV), not green
    assert color[0] <= 10 or color[0] >= 170
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py::test_extract_jersey_color_returns_hsv_tuple -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Write extract_jersey_color implementation**

Add to `sports_analytics/pipeline.py`:

```python
import cv2
from sklearn.cluster import KMeans


def extract_jersey_color(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Extract dominant jersey color from the upper 50% of a bounding box.

    Args:
        frame: BGR image (OpenCV format)
        bbox: (x1, y1, x2, y2) bounding box

    Returns:
        (H, S, V) tuple of the dominant jersey color in OpenCV HSV space (H: 0-180)
    """
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    # Crop upper 50% (jersey region)
    crop = frame[y1:y1 + height // 2, x1:x2]
    if crop.size == 0:
        return (0, 0, 0)

    # Convert to HSV
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pixels = hsv_crop.reshape(-1, 3)

    # K-means with k=3 to separate jersey, skin, background
    kmeans = KMeans(n_clusters=min(3, len(pixels)), random_state=42, n_init=5)
    kmeans.fit(pixels)
    centers = kmeans.cluster_centers_

    # Pick the cluster with highest saturation as the jersey color
    jersey_idx = np.argmax(centers[:, 1])  # column 1 = saturation
    h, s, v = centers[jersey_idx]
    return (int(h), int(s), int(v))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py -k "jersey_color" -v`
Expected: Both PASS.

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: add extract_jersey_color with HSV K-means clustering"
```

---

### Task 4: Team classification function

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py`

- [ ] **Step 1: Write the failing test for classify_teams**

Append to `sports_analytics/tests/test_pipeline.py`:

```python
from sports_analytics.pipeline import classify_teams


def test_classify_teams_returns_two_groups():
    """classify_teams should split jersey colors into exactly 2 teams."""
    # Simulate jersey colors: 5 red-ish, 5 blue-ish
    jersey_colors = [
        (0, 200, 200), (2, 190, 210), (178, 195, 205),  # red-ish (H near 0/180)
        (5, 210, 190), (175, 200, 200),                   # red-ish
        (120, 200, 200), (118, 190, 210), (122, 195, 205),  # blue-ish
        (115, 210, 190), (125, 200, 200),                    # blue-ish
    ]
    labels = classify_teams(jersey_colors)
    assert len(labels) == 10
    # Should have exactly 2 unique labels
    unique_labels = set(labels)
    assert len(unique_labels) == 2
    # All red-ish should be same team, all blue-ish same team
    red_labels = set(labels[:5])
    blue_labels = set(labels[5:])
    assert len(red_labels) == 1
    assert len(blue_labels) == 1
    assert red_labels != blue_labels


def test_classify_teams_handles_few_detections():
    """classify_teams should handle edge case of fewer than 2 detections."""
    labels = classify_teams([(120, 200, 200)])
    assert labels == [0]

    labels = classify_teams([])
    assert labels == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py::test_classify_teams_returns_two_groups -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Write classify_teams implementation**

Add to `sports_analytics/pipeline.py`:

```python
def classify_teams(jersey_colors: list[tuple[int, int, int]]) -> list[int]:
    """Cluster jersey colors into 2 teams using K-means.

    Args:
        jersey_colors: List of (H, S, V) tuples from extract_jersey_color.

    Returns:
        List of team labels (0 or 1), one per input color.
    """
    if len(jersey_colors) == 0:
        return []
    if len(jersey_colors) == 1:
        return [0]

    colors_array = np.array(jersey_colors, dtype=np.float32)

    # Hue is circular (0-180 in OpenCV). Convert to sin/cos to handle wraparound.
    hue_rad = colors_array[:, 0] * np.pi / 90  # 0-180 -> 0-2*pi
    features = np.column_stack([
        np.sin(hue_rad),
        np.cos(hue_rad),
        colors_array[:, 1] / 255.0,  # normalize saturation
        colors_array[:, 2] / 255.0,  # normalize value
    ])

    k = min(2, len(jersey_colors))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    return labels.tolist()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py -k "classify_teams" -v`
Expected: Both PASS.

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: add classify_teams with circular hue-aware K-means"
```

---

### Task 5: Frame annotation function

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py`

- [ ] **Step 1: Write the failing test for annotate_frame**

Append to `sports_analytics/tests/test_pipeline.py`:

```python
from sports_analytics.pipeline import annotate_frame


def test_annotate_frame_returns_modified_frame():
    """annotate_frame should return a frame with annotations drawn on it."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [
        {"bbox": (10, 10, 60, 100), "confidence": 0.9},
        {"bbox": (200, 50, 260, 150), "confidence": 0.8},
    ]
    team_labels = [0, 1]
    annotated = annotate_frame(frame, detections, team_labels)
    assert annotated.shape == frame.shape
    # Frame should be modified (not all zeros anymore)
    assert annotated.sum() > 0


def test_annotate_frame_handles_empty_detections():
    """annotate_frame should handle zero detections gracefully."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    annotated = annotate_frame(frame, [], [])
    assert annotated.shape == frame.shape
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py::test_annotate_frame_returns_modified_frame -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Write annotate_frame implementation**

Add to `sports_analytics/pipeline.py`:

```python
# Team colors for visualization (BGR format)
TEAM_COLORS = {
    0: (0, 0, 255),    # Red for Team A
    1: (255, 165, 0),  # Blue-ish for Team B
}


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict],
    team_labels: list[int],
) -> np.ndarray:
    """Draw bounding boxes and team player counts on a frame.

    Args:
        frame: BGR image
        detections: List of dicts with 'bbox' and 'confidence'
        team_labels: List of team labels (0 or 1), one per detection

    Returns:
        Annotated copy of the frame.
    """
    annotated = frame.copy()

    team_counts = {0: 0, 1: 0}
    for det, team in zip(detections, team_labels):
        x1, y1, x2, y2 = det["bbox"]
        color = TEAM_COLORS.get(team, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"T{team + 1} {det['confidence']:.2f}"
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        team_counts[team] = team_counts.get(team, 0) + 1

    # Overlay total counts at top of frame
    count_text = f"Team 1: {team_counts[0]}  |  Team 2: {team_counts[1]}"
    cv2.putText(annotated, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    return annotated
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest sports_analytics/tests/test_pipeline.py -k "annotate_frame" -v`
Expected: Both PASS.

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: add annotate_frame with team-colored bounding boxes"
```

---

### Task 6: CLI entry point and two-pass orchestration

**Files:**
- Create: `sports_analytics/main.py`

- [ ] **Step 1: Write main.py with two-pass pipeline and report generation**

```python
# sports_analytics/main.py
import argparse
import csv
import os
import sys

import cv2
import numpy as np

from sports_analytics.pipeline import (
    annotate_frame,
    classify_teams,
    detect_players,
    extract_jersey_color,
)


def run_pipeline(input_path: str, output_dir: str) -> None:
    """Run the two-pass sports analytics pipeline.

    Pass 1: Detect players in every frame, extract jersey colors.
    Pass 2: Classify teams globally, annotate frames, write output video + CSV.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video '{input_path}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")

    # --- Pass 1: Detection + color extraction ---
    print("\n--- Pass 1: Detecting players and extracting jersey colors ---")
    frame_data = []  # List of (frame_number, detections, jersey_colors)

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detect_players(frame)
        jersey_colors = []
        for det in detections:
            color = extract_jersey_color(frame, det["bbox"])
            jersey_colors.append(color)

        frame_data.append((frame_num, detections, jersey_colors))

        if frame_num % 30 == 0:
            print(f"  Frame {frame_num}/{total_frames} — {len(detections)} players detected")

        frame_num += 1

    cap.release()

    # --- Global team classification ---
    print("\n--- Classifying teams from all jersey colors ---")
    all_colors = []
    color_to_frame_idx = []  # Maps each color back to (frame_idx, detection_idx)
    for frame_idx, (_, detections, jersey_colors) in enumerate(frame_data):
        for det_idx, color in enumerate(jersey_colors):
            all_colors.append(color)
            color_to_frame_idx.append((frame_idx, det_idx))

    if all_colors:
        all_team_labels = classify_teams(all_colors)
    else:
        all_team_labels = []

    # Build per-frame team label lists
    frame_team_labels = [[] for _ in frame_data]
    for global_idx, (frame_idx, det_idx) in enumerate(color_to_frame_idx):
        frame_team_labels[frame_idx].append(all_team_labels[global_idx])

    # --- Pass 2: Annotate and write output ---
    print("\n--- Pass 2: Annotating video and generating report ---")
    os.makedirs(output_dir, exist_ok=True)

    video_out_path = os.path.join(output_dir, "annotated_video.mp4")
    csv_out_path = os.path.join(output_dir, "frame_stats.csv")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))

    cap = cv2.VideoCapture(input_path)
    csv_rows = []

    for frame_idx, (frame_num, detections, _) in enumerate(frame_data):
        ret, frame = cap.read()
        if not ret:
            break

        team_labels = frame_team_labels[frame_idx]
        annotated = annotate_frame(frame, detections, team_labels)
        writer.write(annotated)

        team_a = sum(1 for t in team_labels if t == 0)
        team_b = sum(1 for t in team_labels if t == 1)
        timestamp = frame_num / fps if fps > 0 else 0.0
        csv_rows.append({
            "frame_number": frame_num,
            "timestamp": f"{timestamp:.2f}",
            "team_a_count": team_a,
            "team_b_count": team_b,
            "total_players": team_a + team_b,
        })

    cap.release()
    writer.release()

    # Write CSV
    with open(csv_out_path, "w", newline="") as f:
        fieldnames = ["frame_number", "timestamp", "team_a_count", "team_b_count", "total_players"]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(csv_rows)

    # Print summary
    if csv_rows:
        team_a_counts = [r["team_a_count"] for r in csv_rows]
        team_b_counts = [r["team_b_count"] for r in csv_rows]
        total_counts = [r["total_players"] for r in csv_rows]
        print(f"\n--- Summary ---")
        print(f"Frames processed: {len(csv_rows)}")
        print(f"Team 1 — avg: {np.mean(team_a_counts):.1f}, min: {min(team_a_counts)}, max: {max(team_a_counts)}")
        print(f"Team 2 — avg: {np.mean(team_b_counts):.1f}, min: {min(team_b_counts)}, max: {max(team_b_counts)}")
        print(f"Total  — avg: {np.mean(total_counts):.1f}, min: {min(total_counts)}, max: {max(total_counts)}")

    print(f"\nOutput video: {video_out_path}")
    print(f"Output CSV:   {csv_out_path}")


def main():
    parser = argparse.ArgumentParser(description="Sports Analytics — Soccer Player Detection & Team Classification")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", default="sports_analytics/output", help="Output directory (default: sports_analytics/output)")
    args = parser.parse_args()

    run_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test the CLI runs end-to-end on sample video**

Run: `python -m sports_analytics.main --input sports_analytics/sample.mp4 --output sports_analytics/output`
Expected: Pipeline runs, prints frame progress, generates `sports_analytics/output/annotated_video.mp4` and `sports_analytics/output/frame_stats.csv`, prints summary stats.

- [ ] **Step 3: Verify outputs exist and are valid**

Run:
```bash
ls -la sports_analytics/output/
head -5 sports_analytics/output/frame_stats.csv
```
Expected: `annotated_video.mp4` has non-zero size, CSV has header row + data rows.

- [ ] **Step 4: Commit**

```bash
git add sports_analytics/main.py
git commit -m "feat: add CLI entry point with two-pass pipeline orchestration"
```

---

### Task 7: Run all tests and final verification

**Files:** None (verification only)

- [ ] **Step 1: Run full test suite**

Run: `python -m pytest sports_analytics/tests/ -v`
Expected: All tests PASS.

- [ ] **Step 2: Run pipeline end-to-end on sample video**

Run: `python -m sports_analytics.main --input sports_analytics/sample.mp4 --output sports_analytics/output`
Expected: Clean run, annotated video + CSV generated, summary printed.

- [ ] **Step 3: Spot-check annotated video**

Open `sports_analytics/output/annotated_video.mp4` and verify:
- Bounding boxes are drawn around detected players
- Two different colors visible (Team 1 vs Team 2)
- Player count overlay visible at top of frame

- [ ] **Step 4: Spot-check CSV**

Run: `head -20 sports_analytics/output/frame_stats.csv`
Expected: Columns `frame_number,timestamp,team_a_count,team_b_count,total_players` with reasonable values.

- [ ] **Step 5: Final commit with any fixes**

```bash
git add -A sports_analytics/
git commit -m "feat: complete sports analytics pipeline — detection, classification, annotation"
```
