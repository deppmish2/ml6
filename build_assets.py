"""Generate chart PNG and sample annotated-frame PNG for embedding in the deck."""
import csv
import os

import cv2
import matplotlib.pyplot as plt

OUT_DIR = "deck_assets"
os.makedirs(OUT_DIR, exist_ok=True)


def chart_team_counts():
    rows = []
    with open("sports_analytics/output/frame_stats.csv") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    t = [float(r["timestamp"]) for r in rows]
    a_raw = [int(r["team_a_count"]) for r in rows]
    b_raw = [int(r["team_b_count"]) for r in rows]
    o_raw = [int(r.get("other_count", 0)) for r in rows]
    a_s = [int(r["team_a_smoothed"]) for r in rows]
    b_s = [int(r["team_b_smoothed"]) for r in rows]
    o_s = [int(r.get("other_smoothed", 0)) for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)

    ax1.plot(t, a_raw, color="#d33", alpha=0.30, linewidth=0.9, label="Team A (raw)")
    ax1.plot(t, a_s, color="#d33", linewidth=2.0, label="Team A (smoothed, w=5)")
    ax1.plot(t, b_raw, color="#26a", alpha=0.30, linewidth=0.9, label="Team B (raw)")
    ax1.plot(t, b_s, color="#26a", linewidth=2.0, label="Team B (smoothed, w=5)")
    ax1.plot(t, o_s, color="#caa00b", linewidth=1.8, linestyle="--",
             label="Other / keeper-ref (smoothed)")
    ax1.set_ylabel("Players on screen")
    ax1.set_title("Per-team player counts over 60s broadcast clip (k=3, pitch-masked)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8)

    total_s = [x + y for x, y in zip(a_s, b_s)]
    ax2.fill_between(t, 0, a_s, color="#d33", alpha=0.55, label="Team A")
    ax2.fill_between(t, a_s, total_s, color="#26a", alpha=0.55, label="Team B")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Stacked count")
    ax2.set_title("Stacked smoothed counts (Team A + Team B)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "team_counts.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def sample_frame():
    cap = cv2.VideoCapture("sports_analytics/output/annotated_video.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 250)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return
    path = os.path.join(OUT_DIR, "sample_frame.png")
    cv2.imwrite(path, frame)
    print("wrote", path)


def architecture_diagram():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axis("off")

    boxes = [
        (0.02, 0.55, 0.16, 0.30, "Video\n(MP4)", "#eef"),
        (0.21, 0.55, 0.18, 0.30, "Pass 1:\nDetect (YOLOv8s)\n+ pitch mask", "#ffe8d1"),
        (0.42, 0.55, 0.18, 0.30, "Jersey HSV hist\n(torso strip,\ngrass-masked)", "#ffe8d1"),
        (0.63, 0.55, 0.18, 0.30, "Global K-means\n(k=3, sorted by\nsize)", "#fde2e4"),
        (0.84, 0.55, 0.14, 0.30, "Per-frame\nA / B / Other", "#fde2e4"),
        (0.21, 0.12, 0.18, 0.30, "Pass 2:\nAnnotate frames", "#d6f0d6"),
        (0.42, 0.12, 0.18, 0.30, "Temporal\nsmoothing\n(rolling w=5)", "#d6f0d6"),
        (0.63, 0.12, 0.18, 0.30, "Summary\nshift detector", "#d6f0d6"),
        (0.84, 0.12, 0.14, 0.30, "annotated.mp4\n+ CSV + TXT", "#eef"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    arrows = [
        (0.18, 0.70, 0.21, 0.70),
        (0.39, 0.70, 0.42, 0.70),
        (0.60, 0.70, 0.63, 0.70),
        (0.81, 0.70, 0.84, 0.70),
        (0.91, 0.55, 0.30, 0.42),  # wrap back
        (0.39, 0.27, 0.42, 0.27),
        (0.60, 0.27, 0.63, 0.27),
        (0.81, 0.27, 0.84, 0.27),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=1.4))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    path = os.path.join(OUT_DIR, "architecture.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def roadmap_diagram():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    phases = [
        ("Phase 0\nWeek 0-1\nKickoff & Eval Harness",  0,  2, "#dbe7ff"),
        ("Phase 1\nWeek 2-4\nMVP & Baselines",          2,  3, "#cfe2cf"),
        ("Phase 2\nWeek 5-8\nTracking, Robust Color",   5,  4, "#fde2c4"),
        ("Phase 3\nWeek 9-12\nProductization & Monitoring", 9, 4, "#f7c8c8"),
    ]
    owners = [
        ("PM:  customer access, success metrics, weekly demo",       0,  12, 4.2),
        ("Senior ML:  architecture, eval, model upgrades, mentorship", 0, 12, 3.4),
        ("Junior ML:  data ops, feature work, dashboard, instrumentation", 0, 12, 2.6),
    ]
    for label, start, span, color in phases:
        ax.add_patch(plt.Rectangle((start, 0.4), span, 1.0, facecolor=color, edgecolor="#333", linewidth=1.2))
        ax.text(start + span / 2, 0.9, label, ha="center", va="center", fontsize=9.5)
    for label, x, w, y in owners:
        ax.add_patch(plt.Rectangle((x, y - 0.35), w, 0.7, facecolor="#f3f3f3", edgecolor="#aaa"))
        ax.text(x + 0.15, y, label, ha="left", va="center", fontsize=9)

    ax.set_xlim(-0.5, 13)
    ax.set_ylim(0, 5)
    ax.set_xticks(range(0, 13))
    ax.set_xlabel("Week")
    ax.set_yticks([])
    ax.set_title("12-week roadmap and team load (Junior ML + Senior ML + PM)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    path = os.path.join(OUT_DIR, "roadmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def usecase1_sketch():
    """Toy chart that hints at semi-supervised seeded clustering."""
    import numpy as np
    rng = np.random.default_rng(7)
    n_total = 600
    clusters = []
    centers = [(-3, 0), (3, 0), (0, 3), (0, -3)]
    for cx, cy in centers:
        pts = rng.normal(loc=(cx, cy), scale=0.9, size=(n_total // 4, 2))
        clusters.append(pts)
    pts = np.vstack(clusters)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.scatter(pts[:, 0], pts[:, 1], s=8, color="#999", alpha=0.55)
    seed_idx = rng.choice(len(pts), 40, replace=False)
    seed_pts = pts[seed_idx]
    colors = ["#d33", "#26a", "#2a2", "#a2a"]
    for cluster_i, (cx, cy) in enumerate(centers):
        d = np.linalg.norm(seed_pts - np.array([cx, cy]), axis=1)
        mask = d < 1.6
        ax.scatter(seed_pts[mask, 0], seed_pts[mask, 1],
                   s=70, color=colors[cluster_i], edgecolor="black",
                   label=f"labeled cluster {cluster_i + 1}")
    ax.set_title("Input: 1,600 breakdowns; only 40 labeled (highlighted)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    for cluster_i, (cx, cy) in enumerate(centers):
        d = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        mask = d < 2.0
        ax.scatter(pts[mask, 0], pts[mask, 1], s=8, color=colors[cluster_i], alpha=0.6,
                   label=f"propagated cluster {cluster_i + 1}")
    ax.set_title("Output: seeded clusters propagated to all 1,560 unlabeled points")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "usecase1_sketch.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    chart_team_counts()
    sample_frame()
    architecture_diagram()
    roadmap_diagram()
    usecase1_sketch()
