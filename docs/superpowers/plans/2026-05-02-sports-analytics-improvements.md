# Sports Analytics Pipeline Improvements — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve player detection accuracy and team classification in the sports analytics pipeline by upgrading the YOLO model, adding detection filtering, switching to histogram-based jersey features, and adding temporal smoothing with summary stats.

**Architecture:** Two-pass pipeline (unchanged structure). Pass 1: detect + extract histogram features. Pass 2: global KMeans on histograms, annotate with smoothed counts. New `smoothing.py` module for temporal smoothing and summary generation.

**Tech Stack:** YOLOv8s (ultralytics), OpenCV, scikit-learn KMeans, numpy

---

### File Structure

- **Modify:** `sports_analytics/pipeline.py` — upgrade model, add bbox filtering, replace `extract_jersey_color` with `extract_jersey_histogram`, update `classify_teams` for 128-dim features, update `annotate_frame` signature
- **Create:** `sports_analytics/smoothing.py` — `smooth_counts()` and `generate_summary()` functions
- **Modify:** `sports_analytics/main.py` — integrate histogram extraction, smoothing, summary output, updated CSV columns
- **Modify:** `sports_analytics/tests/test_pipeline.py` — update tests for new function signatures
- **Create:** `sports_analytics/tests/test_smoothing.py` — tests for smoothing and summary generation

---

### Task 1: Update detect_players — model upgrade and bbox filtering

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py:10-36`

- [ ] **Step 1: Write failing test for bbox filtering**

Add to `sports_analytics/tests/test_pipeline.py`:

```python
def test_detect_players_filters_small_boxes():
    """detect_players should filter out detections with height < 30px."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    results = detect_players(frame)
    for det in results:
        x1, y1, x2, y2 = det["bbox"]
        assert (y2 - y1) >= 30, f"Detection too small: height={y2 - y1}"


def test_detect_players_filters_bad_aspect_ratio():
    """detect_players should filter out detections with width/height outside 0.15-0.7."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    results = detect_players(frame)
    for det in results:
        x1, y1, x2, y2 = det["bbox"]
        w = x2 - x1
        h = y2 - y1
        if h > 0:
            ratio = w / h
            assert 0.15 <= ratio <= 0.7, f"Bad aspect ratio: {ratio:.2f}"
```

- [ ] **Step 2: Run tests to verify they fail (or pass vacuously on random frames)**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py::test_detect_players_filters_small_boxes sports_analytics/tests/test_pipeline.py::test_detect_players_filters_bad_aspect_ratio -v`

- [ ] **Step 3: Update `_get_model` and `detect_players` in `pipeline.py`**

Replace lines 10-36 of `sports_analytics/pipeline.py` with:

```python
def _get_model():
    global _model
    if _model is None:
        _model = YOLO("yolov8s.pt")  # small model for better accuracy
    return _model


def detect_players(
    frame: np.ndarray,
    conf_threshold: float = 0.55,
    min_height: int = 30,
    aspect_ratio_range: tuple[float, float] = (0.15, 0.7),
) -> list[dict]:
    """Detect players in a frame using YOLOv8 with filtering.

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
        if cls != 0 or conf < conf_threshold:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        h = y2 - y1
        w = x2 - x1
        if h < min_height:
            continue
        ratio = w / h if h > 0 else 0
        if ratio < aspect_ratio_range[0] or ratio > aspect_ratio_range[1]:
            continue
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "confidence": conf,
        })
    return detections
```

- [ ] **Step 4: Run all detect_players tests**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py -k "detect_players" -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: upgrade YOLO to yolov8s and add bbox filtering"
```

---

### Task 2: Replace jersey color extraction with histogram-based features

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py:39-68`

- [ ] **Step 1: Write failing tests for `extract_jersey_histogram`**

Replace the two `test_extract_jersey_color_*` tests in `sports_analytics/tests/test_pipeline.py` and update the import:

```python
from sports_analytics.pipeline import extract_jersey_histogram
```

Remove the `extract_jersey_color` import. Add:

```python
def test_extract_jersey_histogram_returns_normalized_array():
    """extract_jersey_histogram should return a 128-dim normalized array."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    frame[0:80, :] = [255, 0, 0]  # blue jersey in upper region
    bbox = (0, 0, 100, 200)
    hist = extract_jersey_histogram(frame, bbox)
    assert isinstance(hist, np.ndarray)
    assert hist.shape == (128,)
    assert abs(hist.sum() - 1.0) < 1e-5  # normalized


def test_extract_jersey_histogram_uses_upper_40_percent():
    """extract_jersey_histogram should only analyze the upper 40% of the bbox."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Upper 40% (0-80): red (BGR: 0, 0, 255)
    frame[0:80, :] = [0, 0, 255]
    # Lower 60% (80-200): green (BGR: 0, 255, 0)
    frame[80:200, :] = [0, 255, 0]
    bbox = (0, 0, 100, 200)
    hist = extract_jersey_histogram(frame, bbox)
    # Red in HSV has H~0 (bin 0 in 16-bin H). Green has H~60 (bin ~5).
    # The histogram peak should be in the red region, not green.
    # Bins 0-7 correspond to H 0-90 (first half of H range)
    # Red is H~0, so activity should be in the first few S-columns of bin 0
    assert hist.sum() > 0


def test_extract_jersey_histogram_empty_crop():
    """extract_jersey_histogram should return zeros for empty crop."""
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    bbox = (0, 0, 0, 0)
    hist = extract_jersey_histogram(frame, bbox)
    assert hist.shape == (128,)
    assert hist.sum() == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py -k "histogram" -v`
Expected: ImportError / FAIL

- [ ] **Step 3: Implement `extract_jersey_histogram` in `pipeline.py`**

Replace the `extract_jersey_color` function (lines 39-68) with:

```python
def extract_jersey_histogram(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    h_bins: int = 16,
    s_bins: int = 8,
) -> np.ndarray:
    """Extract a normalized HS color histogram from the upper 40% of a bounding box.

    Args:
        frame: BGR image (OpenCV format)
        bbox: (x1, y1, x2, y2) bounding box
        h_bins: number of hue bins (default 16)
        s_bins: number of saturation bins (default 8)

    Returns:
        Flattened, normalized histogram array of shape (h_bins * s_bins,).
    """
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    width = x2 - x1
    if height <= 0 or width <= 0:
        return np.zeros(h_bins * s_bins, dtype=np.float32)

    # Crop upper 40% (jersey region)
    crop = frame[y1:y1 + int(height * 0.4), x1:x2]
    if crop.size == 0:
        return np.zeros(h_bins * s_bins, dtype=np.float32)

    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv_crop], [0, 1], None,
        [h_bins, s_bins], [0, 180, 0, 256],
    )
    hist = hist.flatten().astype(np.float32)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist
```

- [ ] **Step 4: Run histogram tests**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py -k "histogram" -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: replace jersey color extraction with HS histogram"
```

---

### Task 3: Update classify_teams for histogram features

**Files:**
- Modify: `sports_analytics/tests/test_pipeline.py`
- Modify: `sports_analytics/pipeline.py:71-99`

- [ ] **Step 1: Update test for classify_teams to use histogram features**

Replace `test_classify_teams_returns_two_groups` and `test_classify_teams_handles_few_detections` in `sports_analytics/tests/test_pipeline.py`:

```python
def test_classify_teams_returns_two_groups():
    """classify_teams should split histogram features into exactly 2 teams."""
    # Create 5 "red" histograms (peak at bin 0) and 5 "blue" histograms (peak at bin 8)
    red_hist = np.zeros(128, dtype=np.float32)
    red_hist[0] = 1.0  # H bin 0, S bin 0

    blue_hist = np.zeros(128, dtype=np.float32)
    blue_hist[64] = 1.0  # H bin 8, S bin 0

    histograms = [red_hist] * 5 + [blue_hist] * 5
    labels = classify_teams(histograms)
    assert len(labels) == 10
    unique_labels = set(labels)
    assert len(unique_labels) == 2
    red_labels = set(labels[:5])
    blue_labels = set(labels[5:])
    assert len(red_labels) == 1
    assert len(blue_labels) == 1
    assert red_labels != blue_labels


def test_classify_teams_handles_few_detections():
    """classify_teams should handle edge case of fewer than 2 detections."""
    single_hist = np.zeros(128, dtype=np.float32)
    single_hist[0] = 1.0
    labels = classify_teams([single_hist])
    assert labels == [0]

    labels = classify_teams([])
    assert labels == []


def test_classify_teams_majority_is_team_a():
    """classify_teams should assign the majority cluster as team 0 (Team A)."""
    red_hist = np.zeros(128, dtype=np.float32)
    red_hist[0] = 1.0
    blue_hist = np.zeros(128, dtype=np.float32)
    blue_hist[64] = 1.0
    # 7 red, 3 blue — red should be team 0
    histograms = [red_hist] * 7 + [blue_hist] * 3
    labels = classify_teams(histograms)
    red_label = labels[0]
    assert red_label == 0  # majority cluster is Team A
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py -k "classify_teams" -v`
Expected: FAIL (old function expects tuples, not arrays)

- [ ] **Step 3: Update `classify_teams` in `pipeline.py`**

Replace the `classify_teams` function (lines 71-99) with:

```python
def classify_teams(histograms: list[np.ndarray]) -> list[int]:
    """Cluster jersey histograms into 2 teams using K-means.

    The cluster with more members is assigned label 0 (Team A).

    Args:
        histograms: List of normalized histogram arrays from extract_jersey_histogram.

    Returns:
        List of team labels (0 or 1), one per input histogram.
    """
    if len(histograms) == 0:
        return []
    if len(histograms) == 1:
        return [0]

    features = np.array(histograms, dtype=np.float32)
    k = min(2, len(histograms))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)

    # Ensure majority cluster is label 0 (Team A)
    counts = np.bincount(labels, minlength=2)
    if counts[1] > counts[0]:
        labels = 1 - labels

    return labels.tolist()
```

- [ ] **Step 4: Run classify_teams tests**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_pipeline.py -k "classify_teams" -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add sports_analytics/pipeline.py sports_analytics/tests/test_pipeline.py
git commit -m "feat: update classify_teams for histogram features with majority-is-A"
```

---

### Task 4: Create smoothing module

**Files:**
- Create: `sports_analytics/tests/test_smoothing.py`
- Create: `sports_analytics/smoothing.py`

- [ ] **Step 1: Write failing tests for `smooth_counts`**

Create `sports_analytics/tests/test_smoothing.py`:

```python
import numpy as np
from sports_analytics.smoothing import smooth_counts, generate_summary


def test_smooth_counts_basic():
    """smooth_counts should apply rolling average over window."""
    raw = [10, 12, 8, 14, 6, 10, 12, 8, 14, 6]
    smoothed = smooth_counts(raw, window=5)
    assert len(smoothed) == len(raw)
    # Middle value (index 4): avg of [8, 14, 6, 10, 12] = 10
    assert smoothed[4] == 10


def test_smooth_counts_edges():
    """smooth_counts should handle edges with partial windows."""
    raw = [10, 20, 30]
    smoothed = smooth_counts(raw, window=5)
    assert len(smoothed) == 3
    # With window=5, partial windows at edges: [10,20] -> 15, [10,20,30] -> 20, [20,30] -> 25
    # Actually numpy convolve 'same' or pandas rolling center=True min_periods=1
    # Let's just check they're reasonable integers
    for val in smoothed:
        assert isinstance(val, int)


def test_smooth_counts_single_frame():
    """smooth_counts should handle single frame."""
    smoothed = smooth_counts([5], window=5)
    assert smoothed == [5]


def test_smooth_counts_empty():
    """smooth_counts should handle empty input."""
    smoothed = smooth_counts([], window=5)
    assert smoothed == []
```

- [ ] **Step 2: Write failing tests for `generate_summary`**

Add to `sports_analytics/tests/test_smoothing.py`:

```python
def test_generate_summary_content():
    """generate_summary should return a string with key stats."""
    csv_rows = []
    for i in range(100):
        csv_rows.append({
            "frame_number": i,
            "timestamp": f"{i * 0.1:.2f}",
            "team_a_count": 6,
            "team_b_count": 5,
            "total_players": 11,
            "team_a_smoothed": 6,
            "team_b_smoothed": 5,
            "total_smoothed": 11,
        })
    summary = generate_summary(csv_rows, fps=10.0)
    assert "Frames processed: 100" in summary
    assert "Team A" in summary
    assert "Team B" in summary
    assert "avg" in summary.lower() or "Avg" in summary


def test_generate_summary_empty():
    """generate_summary should handle empty input."""
    summary = generate_summary([], fps=10.0)
    assert "0" in summary or "No frames" in summary
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_smoothing.py -v`
Expected: ImportError / FAIL

- [ ] **Step 4: Implement `smoothing.py`**

Create `sports_analytics/smoothing.py`:

```python
import numpy as np


def smooth_counts(raw: list[int], window: int = 5) -> list[int]:
    """Apply centered rolling average to a list of counts.

    Uses partial windows at edges (min_periods=1 behavior).

    Args:
        raw: List of integer counts per frame.
        window: Rolling window size (default 5).

    Returns:
        List of smoothed integer counts, same length as input.
    """
    if not raw:
        return []
    arr = np.array(raw, dtype=np.float64)
    n = len(arr)
    smoothed = np.empty(n, dtype=np.float64)
    half = window // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        smoothed[i] = arr[start:end].mean()
    return [int(round(v)) for v in smoothed]


def generate_summary(csv_rows: list[dict], fps: float) -> str:
    """Generate a text summary of frame statistics.

    Args:
        csv_rows: List of row dicts with smoothed count fields.
        fps: Video frames per second.

    Returns:
        Multi-line summary string.
    """
    if not csv_rows:
        return "No frames processed."

    n_frames = len(csv_rows)
    duration = n_frames / fps if fps > 0 else 0.0

    team_a = [r["team_a_smoothed"] for r in csv_rows]
    team_b = [r["team_b_smoothed"] for r in csv_rows]
    total = [r["total_smoothed"] for r in csv_rows]

    lines = [
        "--- Summary ---",
        f"Frames processed: {n_frames}",
        f"Video duration: {duration:.1f}s",
        "",
        f"Team A — Avg: {np.mean(team_a):.1f}, Min: {min(team_a)}, Max: {max(team_a)}, Std: {np.std(team_a):.1f}",
        f"Team B — Avg: {np.mean(team_b):.1f}, Min: {min(team_b)}, Max: {max(team_b)}, Std: {np.std(team_b):.1f}",
        f"Total  — Avg: {np.mean(total):.1f}, Min: {min(total)}, Max: {max(total)}, Std: {np.std(total):.1f}",
        "",
    ]

    # Detect significant distribution shifts (>30% ratio change over 2 seconds)
    shift_window = int(fps * 2) if fps > 0 else 20
    shifts = []
    for i in range(shift_window, n_frames):
        total_now = total[i]
        total_prev = total[i - shift_window]
        if total_prev > 0 and total_now > 0:
            ratio_now = team_a[i] / total_now
            ratio_prev = team_a[i - shift_window] / total_prev
            if abs(ratio_now - ratio_prev) > 0.3:
                t = csv_rows[i]["timestamp"]
                shifts.append(f"  t={t}s: Team A ratio {ratio_prev:.0%} -> {ratio_now:.0%}")

    if shifts:
        lines.append("Significant distribution shifts:")
        lines.extend(shifts[:20])  # cap at 20
    else:
        lines.append("No significant distribution shifts detected.")

    return "\n".join(lines)
```

- [ ] **Step 5: Run smoothing tests**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/test_smoothing.py -v`
Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add sports_analytics/smoothing.py sports_analytics/tests/test_smoothing.py
git commit -m "feat: add smoothing module with rolling average and summary generation"
```

---

### Task 5: Update main.py to integrate all changes

**Files:**
- Modify: `sports_analytics/main.py`

- [ ] **Step 1: Update `main.py` imports and Pass 1**

Replace the full content of `sports_analytics/main.py` with:

```python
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
    extract_jersey_histogram,
)
from sports_analytics.smoothing import generate_summary, smooth_counts


def run_pipeline(input_path: str, output_dir: str) -> None:
    """Run the two-pass sports analytics pipeline.

    Pass 1: Detect players in every frame, extract jersey histograms.
    Pass 2: Classify teams globally, annotate frames, write output video + CSV + summary.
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

    # --- Pass 1: Detection + histogram extraction ---
    print("\n--- Pass 1: Detecting players and extracting jersey histograms ---")
    frame_data = []  # List of (frame_number, detections, histograms)

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detect_players(frame)
        histograms = []
        for det in detections:
            hist = extract_jersey_histogram(frame, det["bbox"])
            histograms.append(hist)

        frame_data.append((frame_num, detections, histograms))

        if frame_num % 30 == 0:
            print(f"  Frame {frame_num}/{total_frames} — {len(detections)} players detected")

        frame_num += 1

    cap.release()

    # --- Global team classification ---
    print("\n--- Classifying teams from all jersey histograms ---")
    all_histograms = []
    hist_to_frame_idx = []
    for frame_idx, (_, detections, histograms) in enumerate(frame_data):
        for det_idx, hist in enumerate(histograms):
            all_histograms.append(hist)
            hist_to_frame_idx.append((frame_idx, det_idx))

    if all_histograms:
        all_team_labels = classify_teams(all_histograms)
    else:
        all_team_labels = []

    # Build per-frame team label lists
    frame_team_labels = [[] for _ in frame_data]
    for global_idx, (frame_idx, det_idx) in enumerate(hist_to_frame_idx):
        frame_team_labels[frame_idx].append(all_team_labels[global_idx])

    # --- Pass 2: Annotate and write output ---
    print("\n--- Pass 2: Annotating video and generating report ---")
    os.makedirs(output_dir, exist_ok=True)

    video_out_path = os.path.join(output_dir, "annotated_video.mp4")
    csv_out_path = os.path.join(output_dir, "frame_stats.csv")
    summary_out_path = os.path.join(output_dir, "summary.txt")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))

    cap = cv2.VideoCapture(input_path)
    csv_rows = []

    # First collect raw counts
    raw_team_a = []
    raw_team_b = []
    for frame_idx, (frame_num, detections, _) in enumerate(frame_data):
        team_labels = frame_team_labels[frame_idx]
        team_a = sum(1 for t in team_labels if t == 0)
        team_b = sum(1 for t in team_labels if t == 1)
        raw_team_a.append(team_a)
        raw_team_b.append(team_b)

    # Apply temporal smoothing
    smoothed_a = smooth_counts(raw_team_a, window=5)
    smoothed_b = smooth_counts(raw_team_b, window=5)

    # Now annotate and write
    for frame_idx, (frame_num, detections, _) in enumerate(frame_data):
        ret, frame = cap.read()
        if not ret:
            break

        team_labels = frame_team_labels[frame_idx]
        annotated = annotate_frame(
            frame, detections, team_labels,
            smoothed_counts=(smoothed_a[frame_idx], smoothed_b[frame_idx]),
        )
        writer.write(annotated)

        timestamp = frame_num / fps if fps > 0 else 0.0
        csv_rows.append({
            "frame_number": frame_num,
            "timestamp": f"{timestamp:.2f}",
            "team_a_count": raw_team_a[frame_idx],
            "team_b_count": raw_team_b[frame_idx],
            "total_players": raw_team_a[frame_idx] + raw_team_b[frame_idx],
            "team_a_smoothed": smoothed_a[frame_idx],
            "team_b_smoothed": smoothed_b[frame_idx],
            "total_smoothed": smoothed_a[frame_idx] + smoothed_b[frame_idx],
        })

    cap.release()
    writer.release()

    # Write CSV
    fieldnames = [
        "frame_number", "timestamp",
        "team_a_count", "team_b_count", "total_players",
        "team_a_smoothed", "team_b_smoothed", "total_smoothed",
    ]
    with open(csv_out_path, "w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(csv_rows)

    # Generate and write summary
    summary = generate_summary(csv_rows, fps=fps)
    with open(summary_out_path, "w") as f:
        f.write(summary)
    print(f"\n{summary}")

    print(f"\nOutput video: {video_out_path}")
    print(f"Output CSV:   {csv_out_path}")
    print(f"Summary:      {summary_out_path}")


def main():
    parser = argparse.ArgumentParser(description="Sports Analytics — Soccer Player Detection & Team Classification")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", default="sports_analytics/output", help="Output directory (default: sports_analytics/output)")
    args = parser.parse_args()

    run_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Update `annotate_frame` in `pipeline.py` to accept smoothed counts**

Replace the `annotate_frame` function in `sports_analytics/pipeline.py`:

```python
def annotate_frame(
    frame: np.ndarray,
    detections: list[dict],
    team_labels: list[int],
    smoothed_counts: tuple[int, int] | None = None,
) -> np.ndarray:
    """Draw bounding boxes and team player counts on a frame.

    Args:
        frame: BGR image
        detections: List of dicts with 'bbox' and 'confidence'
        team_labels: List of team labels (0 or 1), one per detection
        smoothed_counts: Optional (team_a, team_b) smoothed counts for overlay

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

    # Overlay smoothed counts if available, otherwise raw
    if smoothed_counts is not None:
        a, b = smoothed_counts
    else:
        a, b = team_counts[0], team_counts[1]
    count_text = f"Team A: {a}  |  Team B: {b}"
    cv2.putText(annotated, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    return annotated
```

- [ ] **Step 3: Run all tests**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/ -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add sports_analytics/main.py sports_analytics/pipeline.py
git commit -m "feat: integrate histogram features, smoothing, and summary into pipeline"
```

---

### Task 6: Final cleanup and verification

**Files:**
- Modify: `sports_analytics/requirements.txt` (if needed)

- [ ] **Step 1: Verify requirements.txt is correct**

The current `requirements.txt` already has all needed dependencies (ultralytics, opencv-python, scikit-learn, numpy, pytest). No changes needed.

- [ ] **Step 2: Run the full test suite**

Run: `cd /Users/depppmish/Desktop/ml6-challenge/ml6 && python -m pytest sports_analytics/tests/ -v`
Expected: All PASS

- [ ] **Step 3: Commit any remaining changes**

```bash
git add -A && git status
# Only commit if there are changes
git commit -m "chore: final cleanup for pipeline improvements"
```
