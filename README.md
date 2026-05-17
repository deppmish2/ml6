# ML6 Senior ML Engineer Challenge

This repo contains my submission for the ML6 senior ML engineer take-home challenge. It covers **both** use cases from `challenge.md` at the presentation level, and ships a working implementation for use case 2.

- **Use case 1 — Clustering sensor data:** covered in the presentation (`ml6_challenge_presentation.pptx`). Data lives in `data_sensors.csv`.
- **Use case 2 — Sports analytics:** covered in the presentation **and** implemented end-to-end in `sports_analytics/`.

## Use case 2 — Sports analytics

> Customer B has gathered video data of soccer games. They want to check how many players per team are on the screen at the same time.

The pipeline detects players in each frame, groups them into two teams (plus an "other" bucket for keepers / referees / mis-detections) by clustering their jersey colors, and writes an annotated video, a per-frame CSV, and a text summary.

### Approach

Two-pass design — see `sports_analytics/main.py`:

1. **Pass 1 — detection + feature extraction.** Each frame goes through YOLOv8s (`yolov8s.pt`). Person detections are filtered by confidence, bbox height, aspect ratio, and a **pitch-mask check** that requires the bbox foot to overlap the green pitch (drops spectators, coaches, ball-boys). For every surviving detection we compute a **normalized HS histogram** over the central torso strip, with green-pitch pixels masked out so the histogram describes the jersey, not the background.
2. **Global team classification.** All histograms from all frames are clustered with **K-means (k=3)**. Clusters are relabeled by size: largest → Team A (0), second → Team B (1), smallest → Other (2). Doing the clustering globally (rather than per frame) keeps team identities stable across the video.
3. **Pass 2 — annotation + reporting.** Frames are re-read, boxes drawn with team-coloured labels, and a HUD shows current counts. Per-frame counts are smoothed with a 5-frame centered rolling average to suppress single-frame detection flicker. Outputs:
   - `annotated_video.mp4` — overlaid bboxes + per-frame team counts
   - `frame_stats.csv` — raw and smoothed counts per frame
   - `summary.txt` — duration, per-team averages/min/max, and timestamps of significant distribution shifts

### Project layout

```
.
├── challenge.md                       # Original problem statement
├── senior-ml-engineer-challenge.pdf   # Original brief (PDF)
├── data_sensors.csv                   # Use case 1 data
├── ml6_challenge_presentation.pptx    # Final deck (both use cases)
├── build_deck.py / build_assets.py    # Scripts that build the deck and its assets
├── deck_assets/                       # Generated charts/images used in the deck
├── inspect_frame.py                   # Helper for inspecting single frames
├── yolov8n.pt, yolov8s.pt             # YOLO weights (s used; n kept for comparison)
└── sports_analytics/
    ├── main.py                        # CLI entry point — orchestrates the two passes
    ├── pipeline.py                    # detect_players, extract_jersey_histogram, classify_teams, annotate_frame
    ├── smoothing.py                   # smooth_counts, generate_summary
    ├── requirements.txt
    ├── sample.mp4                     # Input video supplied by the challenge
    ├── output/                        # annotated_video.mp4, frame_stats.csv, summary.txt
    └── tests/                         # pytest unit tests for pipeline + smoothing
```

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r sports_analytics/requirements.txt
```

The first run downloads YOLO weights if they are not already in the project root.

### Run

From the repo root:

```bash
python -m sports_analytics.main \
    --input sports_analytics/sample.mp4 \
    --output sports_analytics/output
```

Arguments:

- `--input` (required) — path to an input video file.
- `--output` (default `sports_analytics/output`) — directory for the annotated video, CSV, and summary.

### Tests

```bash
pytest sports_analytics/tests -q
```

Tests cover the pipeline helpers (detection filters, histogram extraction, team relabeling) and the smoothing / summary utilities. They don't require GPU or the sample video.

### Key design choices and trade-offs

- **YOLOv8s over YOLOv8n.** `s` gave noticeably cleaner detections on this footage at acceptable CPU cost. `yolov8n.pt` is kept around for comparison.
- **Pitch-mask filter.** The single largest source of noise was detections of crowd and bench. A simple HSV pitch mask + "is the bbox foot on the pitch" check removed most of them without needing a fine-tuned model.
- **HS histograms over mean color.** Mean RGB collapses when jerseys have stripes, logos, or shading. A 16×8 H–S histogram (with grass pixels masked) is robust to those and is what `classify_teams` actually clusters.
- **Global K-means with majority-is-A relabeling.** Clustering all detections at once gives stable team IDs over time. Sorting clusters by size makes the labels deterministic for downstream comparison.
- **Temporal smoothing.** A 5-frame centered rolling average is enough to remove single-frame flicker from missed/extra detections without lagging real on/off-screen changes.

### Known limitations

- No tracking: counts are per-frame snapshots, not unique-player counts. Adding ByteTrack or similar would unlock things like time-on-pitch per player.
- Two teams + "other" is hardcoded; a real product would handle goalkeepers and referees as named classes rather than a residual bucket.
- The pitch-color heuristic assumes a green field under broadcast lighting; snow, mud, or artificial turf would need tuning of `PITCH_HSV_LOW` / `PITCH_HSV_HIGH` in `pipeline.py`.

## Use case 1 — Clustering sensor data

Not implemented in code — the presentation covers the proposed approach (semi-supervised clustering seeded by the 40 labelled breakdowns, label propagation to the 1560 unlabelled points, and how to validate / hand off the resulting groups). See `ml6_challenge_presentation.pptx`.
