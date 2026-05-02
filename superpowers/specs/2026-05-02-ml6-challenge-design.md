# ML6 Senior Engineer Challenge — Design Spec

## Overview

Two use cases for an ML6 senior ML engineer interview. Both are presented; Use Case 2 (Sports Analytics) gets a working implementation.

---

## Use Case 1 — Clustering Sensor Data (Presentation Only)

### Problem

1600 machine breakdown records from 20 sensors. 40 are manually labeled into 3 classes (label 1.0: 10, label 2.0: 10, label 3.0: 20). Goal: classify the remaining 1560.

### Approach

Semi-supervised learning using Label Propagation (scikit-learn).

1. **Preprocessing:** StandardScaler normalization on all 20 sensor features.
2. **Dimensionality reduction:** PCA to 2-3D for visualization; optionally used as input features to reduce noise.
3. **Baseline:** K-means (k=3) on all 1600 points — compare cluster assignments to the 40 known labels. Shows partial alignment but ignores label information.
4. **Label Propagation:** Uses graph structure of all 1600 data points + 40 known labels to propagate labels. Directly addresses the challenge requirement of "clustering in combination with labels."
5. **Validation:** Hold out a subset of the 40 labeled points, train on the rest, measure classification accuracy. Visualize in PCA space with label colors.

### Why Label Propagation over K-means

- K-means is purely unsupervised — ignores the 40 labels.
- Label Propagation uses data manifold structure + known labels together.
- Provides confidence scores on propagated labels.
- The challenge explicitly asks for clustering "in combination with" labels — this is the principled way to do it.

---

## Use Case 2 — Sports Analytics (Implementation)

### Problem

Soccer game video. Count how many players per team are visible on screen at any time.

### Architecture

Single-script pipeline with 4 core functions:

```
Input Video → detect_players() → classify_teams() → annotate_frame() → generate_report()
                  |                     |                   |                    |
              YOLOv8              K-means on             Annotated          CSV + summary
              person              jersey HSV             video output        stats
              detections          colors
```

### Components

**`detect_players(frame)`**
- YOLOv8 pretrained model (ultralytics), filter for class `person`.
- Confidence threshold: 0.5.
- Returns: list of bounding boxes + confidence scores.

**`classify_teams(frame, boxes)`**
- For each bounding box, crop the upper 50% (jersey region).
- Convert to HSV color space (robust to lighting).
- K-means (k=3) per crop to find dominant color — pick the most saturated cluster as jersey color (ignores skin/background).
- Collect all jersey colors across detections, then K-means (k=2) to split into Team A vs Team B.
- Global team assignment is done per-batch (accumulate across N frames) rather than per-frame for stability.

**`annotate_frame(frame, boxes, team_labels)`**
- Draw bounding boxes colored by team assignment.
- Overlay per-team player count as text on the frame.

**`generate_report(frame_data)`**
- CSV output: `frame_number, timestamp, team_a_count, team_b_count, total_players`.
- Console summary: average, min, max players per team.

### Key Design Decisions

- **HSV color space** over RGB — more robust to lighting variations.
- **Upper 50% crop** — focuses on jersey, avoids shorts/legs/grass.
- **K-means k=3 per crop** — separates jersey, skin, and background; most saturated cluster is the jersey.
- **Two-pass processing** — Pass 1: run detection + extract jersey colors for all frames. Pass 2: cluster all collected jersey colors into 2 teams (K-means k=2), then re-process frames to assign team labels and annotate. This avoids per-frame flickering and ensures consistent team assignment.
- **No tracking** — kept simple; tracking (ByteTrack/SORT) is discussed as a future improvement in the presentation.

### Tech Stack

- `ultralytics>=8.0` — YOLOv8 detection
- `opencv-python>=4.8` — Video I/O, image processing
- `scikit-learn>=1.3` — K-means clustering
- `numpy>=1.24` — Array operations

### Project Structure

```
ml6-challenge/
├── challenge.md
├── data_sensors.csv
├── senior-ml-engineer-challenge.pdf
├── sports_analytics/
│   ├── main.py              # Entry point — CLI
│   ├── pipeline.py          # Core functions: detect, classify, annotate, report
│   ├── requirements.txt     # Dependencies
│   └── output/              # Generated: annotated video, CSV report
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-05-02-ml6-challenge-design.md
```

### CLI Interface

```bash
python sports_analytics/main.py --input sample.mp4 --output output/
```

**Outputs:**
- `output/annotated_video.mp4` — Annotated video with bounding boxes, team colors, player counts.
- `output/frame_stats.csv` — Per-frame player counts by team.
- Console summary stats.

### Out of Scope

- No object tracking (future improvement).
- No real-time processing.
- No model fine-tuning — pretrained YOLOv8 only.
- No web UI — CLI only.
- Presentation slides are created separately.

---

## Deployment & Value Creation

### Post-Match Analytics Platform

**Target customer:** Football clubs, league analytics departments, sports media companies.

**Value proposition:** Automated tactical analysis from existing match footage — no new hardware needed.

**Cloud architecture (conceptual):**

```
Match video upload → Cloud Storage (GCS/S3)
                         |
                   Cloud Function / Batch Job triggers pipeline
                         |
                   Detection + Classification (GPU VM or Cloud Run GPU)
                         |
                   Results → Database (BigQuery / Postgres)
                         |
                   Dashboard (Streamlit / Looker) — per-match reports
```

**Business value:**
- Player count over time reveals tactical patterns (pressing phases, defensive setups).
- Extensible: heatmaps, formation detection, ball possession estimation.
- Cost-effective: batch processing, no real-time GPU needed.
- Scales to entire leagues — hundreds of games per week.

---

## Roadmap (Team: 1 Junior ML, 1 Senior ML, 1 PM)

### Week 1-2 — Kickoff & Foundation

- **PM:** Define success criteria with customer, set up project tracking.
- **Senior ML:** Set up pipeline, select models, establish evaluation framework.
- **Junior ML:** Data exploration, build data ingestion pipeline.

### Week 3-4 — Core Development

- **Senior ML:** Detection + classification pipeline, model evaluation.
- **Junior ML:** Annotation tooling, edge case collection, visualization.
- **PM:** Stakeholder updates, prepare demo environment.

### Week 5-6 — Integration & Deployment

- **Senior ML:** Cloud deployment, API design, monitoring.
- **Junior ML:** Dashboard/reporting, documentation.
- **PM:** User acceptance testing, demo to customer.

### Acceleration Strategies

- Use pre-trained models (YOLOv8) — don't train from scratch.
- Start with a single camera angle, expand later.
- Weekly demos to customer for fast feedback loops.
- Junior ML pairs with Senior ML on core pipeline in week 1 for knowledge transfer.
