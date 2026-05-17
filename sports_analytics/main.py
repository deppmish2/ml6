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

    # Collect raw counts first for smoothing
    raw_team_a = []
    raw_team_b = []
    raw_other = []
    for frame_idx, (frame_num, detections, _) in enumerate(frame_data):
        team_labels = frame_team_labels[frame_idx]
        raw_team_a.append(sum(1 for t in team_labels if t == 0))
        raw_team_b.append(sum(1 for t in team_labels if t == 1))
        raw_other.append(sum(1 for t in team_labels if t == 2))

    # Apply temporal smoothing
    smoothed_a = smooth_counts(raw_team_a, window=5)
    smoothed_b = smooth_counts(raw_team_b, window=5)
    smoothed_o = smooth_counts(raw_other, window=5)

    csv_rows = []
    for frame_idx, (frame_num, detections, _) in enumerate(frame_data):
        ret, frame = cap.read()
        if not ret:
            break

        team_labels = frame_team_labels[frame_idx]
        annotated = annotate_frame(
            frame, detections, team_labels,
            smoothed_counts=(smoothed_a[frame_idx], smoothed_b[frame_idx], smoothed_o[frame_idx]),
        )
        writer.write(annotated)

        timestamp = frame_num / fps if fps > 0 else 0.0
        raw_total = raw_team_a[frame_idx] + raw_team_b[frame_idx]
        smoothed_total = smoothed_a[frame_idx] + smoothed_b[frame_idx]
        csv_rows.append({
            "frame_number": frame_num,
            "timestamp": f"{timestamp:.2f}",
            "team_a_count": raw_team_a[frame_idx],
            "team_b_count": raw_team_b[frame_idx],
            "other_count": raw_other[frame_idx],
            "total_players": raw_total,
            "team_a_smoothed": smoothed_a[frame_idx],
            "team_b_smoothed": smoothed_b[frame_idx],
            "other_smoothed": smoothed_o[frame_idx],
            "total_smoothed": smoothed_total,
        })

    cap.release()
    writer.release()

    # Write CSV
    fieldnames = [
        "frame_number", "timestamp",
        "team_a_count", "team_b_count", "other_count", "total_players",
        "team_a_smoothed", "team_b_smoothed", "other_smoothed", "total_smoothed",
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
