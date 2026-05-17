"""Diagnostic — inspect a single frame end-to-end.

Reads sports_analytics/sample.mp4 at frame N, re-runs detection (with the
*current* filters and an unfiltered pass for comparison), extracts jersey
histograms, and prints/draws per-detection cluster confidence using the
GLOBAL K-means trained on the full clip.

Usage:
    python inspect_frame.py <frame_number> [<frame_number> ...]

Writes images to diag/:
    frame_<N>_raw.png        : raw YOLO detections, no filter
    frame_<N>_filtered.png   : detections after current filters
    frame_<N>_team.png       : detections with team labels + cluster distance
    frame_<N>_crops.png      : jersey crops (upper 40%) per detection
"""
import os
import sys
import pickle

import cv2
import numpy as np
from sklearn.cluster import KMeans

from sports_analytics.pipeline import (
    _get_model,
    classify_teams,
    extract_jersey_histogram,
    detect_players,
)

VIDEO = "sports_analytics/sample.mp4"
DIAG_DIR = "diag"
CACHE = os.path.join(DIAG_DIR, "_global_state.pkl")
os.makedirs(DIAG_DIR, exist_ok=True)


def detect_unfiltered(frame):
    """Return ALL person detections regardless of filters, for comparison."""
    model = _get_model()
    results = model(frame, verbose=False)[0]
    out = []
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls != 0:
            continue
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        out.append({"bbox": (x1, y1, x2, y2), "confidence": conf})
    return out


def filter_reason(det):
    """Why a raw detection would be dropped by current filters (or None if it passes)."""
    x1, y1, x2, y2 = det["bbox"]
    h, w = y2 - y1, x2 - x1
    if det["confidence"] < 0.55:
        return f"conf={det['confidence']:.2f}<0.55"
    if h < 30:
        return f"h={h}<30"
    ratio = w / h if h > 0 else 0
    if ratio < 0.15 or ratio > 0.7:
        return f"aspect={ratio:.2f} not in [0.15,0.7]"
    return None


def build_global_state():
    """Run detection over the whole clip and fit a global K-means.

    Cached so repeated inspections are fast.
    """
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")

    histograms = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for det in detect_players(frame):
            histograms.append(extract_jersey_histogram(frame, det["bbox"]))
        frame_idx += 1
    cap.release()

    feats = np.array(histograms, dtype=np.float32)
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(feats)
    labels = km.predict(feats)
    counts = np.bincount(labels, minlength=2)
    majority_is_zero = counts[0] >= counts[1]

    state = {
        "kmeans": km,
        "majority_label": 0 if majority_is_zero else 1,
        "n_histograms": len(histograms),
        "cluster_sizes": counts.tolist(),
    }
    with open(CACHE, "wb") as f:
        pickle.dump(state, f)
    return state


def classify_with_confidence(hist, state):
    """Return (team_label_0_or_1, distance_ratio).

    distance_ratio = nearest / farthest distance to the two centroids.
    Lower = more confident, closer to 1.0 = right on the boundary.
    """
    km = state["kmeans"]
    centers = km.cluster_centers_
    d0 = np.linalg.norm(hist - centers[0])
    d1 = np.linalg.norm(hist - centers[1])
    raw_label = 0 if d0 <= d1 else 1
    if state["majority_label"] == 1:
        team = 1 - raw_label
    else:
        team = raw_label
    near = min(d0, d1)
    far = max(d0, d1)
    ratio = near / far if far > 0 else 0.0
    return team, ratio, (d0, d1)


def grab_frame(n):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"could not read frame {n}")
    return frame


def draw(frame, dets, labels=None, extra=None, color=(0, 200, 200)):
    img = frame.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["bbox"]
        c = color
        if labels is not None:
            c = (0, 0, 255) if labels[i] == 0 else (255, 165, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        tag = f"{d['confidence']:.2f}"
        if extra is not None and i < len(extra):
            tag += " " + extra[i]
        cv2.putText(img, tag, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    return img


def crop_strip(frame, dets, target_h=80):
    """Horizontal strip of jersey crops (upper 40% of each bbox)."""
    crops = []
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        h = y2 - y1
        crop = frame[y1:y1 + int(0.4 * h), x1:x2]
        if crop.size == 0:
            continue
        scale = target_h / crop.shape[0]
        new_w = max(1, int(crop.shape[1] * scale))
        crops.append(cv2.resize(crop, (new_w, target_h)))
    if not crops:
        return np.zeros((target_h, 100, 3), dtype=np.uint8)
    sep = np.full((target_h, 4, 3), 80, dtype=np.uint8)
    out = []
    for i, c in enumerate(crops):
        if i:
            out.append(sep)
        out.append(c)
    return np.concatenate(out, axis=1)


def inspect(frame_num, state):
    frame = grab_frame(frame_num)
    raw = detect_unfiltered(frame)
    filtered = detect_players(frame)

    print(f"\n=== frame {frame_num} ({frame_num / 10:.1f}s) ===")
    print(f"  raw person detections  : {len(raw)}")
    print(f"  after current filters  : {len(filtered)}")
    if raw:
        print("  raw boxes (conf, hxw, aspect, drop_reason):")
        for d in raw:
            x1, y1, x2, y2 = d["bbox"]
            h, w = y2 - y1, x2 - x1
            ar = w / h if h > 0 else 0
            reason = filter_reason(d) or "kept"
            print(f"    conf={d['confidence']:.2f}  {h}x{w}  ar={ar:.2f}  -> {reason}")

    teams, ratios, extras = [], [], []
    for d in filtered:
        hist = extract_jersey_histogram(frame, d["bbox"])
        t, r, (d0, d1) = classify_with_confidence(hist, state)
        teams.append(t)
        ratios.append(r)
        extras.append(f"T{t + 1} r={r:.2f}")
    if filtered:
        a = sum(1 for t in teams if t == 0)
        b = sum(1 for t in teams if t == 1)
        avg_r = sum(ratios) / len(ratios)
        weak = sum(1 for r in ratios if r > 0.85)
        print(f"  team split             : A={a}  B={b}")
        print(f"  avg cluster ratio      : {avg_r:.2f}   (1.00 = on boundary, 0.00 = perfectly clear)")
        print(f"  detections on boundary : {weak}/{len(filtered)} have ratio > 0.85")

    cv2.imwrite(f"{DIAG_DIR}/frame_{frame_num}_raw.png",
                draw(frame, raw, color=(0, 200, 200)))
    cv2.imwrite(f"{DIAG_DIR}/frame_{frame_num}_filtered.png",
                draw(frame, filtered, color=(255, 255, 255)))
    cv2.imwrite(f"{DIAG_DIR}/frame_{frame_num}_team.png",
                draw(frame, filtered, labels=teams, extra=extras))
    cv2.imwrite(f"{DIAG_DIR}/frame_{frame_num}_crops.png",
                crop_strip(frame, filtered))


def main():
    if len(sys.argv) < 2:
        # default: dump the suspicious frames from the CSV inspection
        targets = [50, 100, 200, 300, 400, 500, 550]
    else:
        targets = [int(x) for x in sys.argv[1:]]

    state = build_global_state()
    print(f"Global K-means trained on {state['n_histograms']} detections")
    print(f"Cluster sizes: {state['cluster_sizes']}  "
          f"(majority cluster = Team A by convention)")

    for n in targets:
        inspect(n, state)
    print(f"\nDiagnostic images written to {DIAG_DIR}/")


if __name__ == "__main__":
    main()
