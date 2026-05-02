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
