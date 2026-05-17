from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent

# Load model once at module level
_model = None

# HSV range that covers stadium pitch grass under typical broadcast lighting.
PITCH_HSV_LOW = (35, 40, 30)
PITCH_HSV_HIGH = (85, 255, 255)


def _get_model():
    global _model
    if _model is None:
        # Resolve weights relative to the project so tests do not depend on cwd.
        weights_path = PROJECT_DIR / "yolov8s.pt"
        _model = YOLO(str(weights_path if weights_path.is_file() else "yolov8s.pt"))
    return _model


def build_pitch_mask(frame: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of green-pitch pixels in a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, PITCH_HSV_LOW, PITCH_HSV_HIGH)


def _foot_is_on_pitch(
    pitch_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    band_pct: float = 0.12,
    threshold: float = 0.25,
) -> bool:
    """True if a band straddling the bbox's foot line is mostly pitch.

    Args:
        pitch_mask: binary mask (H x W, uint8) of pitch pixels.
        bbox: (x1, y1, x2, y2).
        band_pct: vertical band height as fraction of bbox height, centered on y2.
        threshold: minimum fraction of pitch pixels in that band to count.
    """
    H, W = pitch_mask.shape[:2]
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    if h <= 0:
        return False
    band = max(2, int(band_pct * h))
    by1 = max(0, y2 - band)
    by2 = min(H, y2 + band)
    bx1 = max(0, x1)
    bx2 = min(W, x2)
    if by2 <= by1 or bx2 <= bx1:
        return False
    region = pitch_mask[by1:by2, bx1:bx2]
    if region.size == 0:
        return False
    return bool((region.mean() / 255.0) >= threshold)


def detect_players(
    frame: np.ndarray,
    conf_threshold: float = 0.55,
    min_height: int = 30,
    aspect_ratio_range: tuple[float, float] = (0.15, 0.7),
    require_on_pitch: bool = True,
) -> list[dict]:
    """Detect players in a frame using YOLOv8 with filtering.

    Filters (in order):
        1. COCO class == person (0)
        2. confidence >= conf_threshold
        3. bbox height >= min_height
        4. width/height aspect ratio in aspect_ratio_range
        5. bbox foot is on the pitch (drops spectators, coaches, ball-boys)

    Returns list of dicts with keys:
        - bbox: (x1, y1, x2, y2) as ints
        - confidence: float 0-1
    """
    model = _get_model()
    results = model(frame, verbose=False)[0]
    pitch_mask = build_pitch_mask(frame) if require_on_pitch else None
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
        if pitch_mask is not None and not _foot_is_on_pitch(pitch_mask, (x1, y1, x2, y2)):
            continue
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "confidence": conf,
        })
    return detections


def extract_jersey_histogram(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    h_bins: int = 16,
    s_bins: int = 8,
) -> np.ndarray:
    """Extract a normalized HS histogram from the central torso strip of a bbox.

    The crop is the central 40% of the bbox width and rows 25%-55% of the height
    (torso, below the head). Grass-coloured pixels are masked out so the
    histogram describes the jersey, not the background.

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

    cy1 = y1 + int(0.25 * height)
    cy2 = y1 + int(0.55 * height)
    cx1 = x1 + int(0.30 * width)
    cx2 = x1 + int(0.70 * width)
    if cy2 - cy1 < 2 or cx2 - cx1 < 2:
        # Fall back to the original upper-40% strip for very small boxes.
        cy1, cy2, cx1, cx2 = y1, y1 + max(2, int(0.4 * height)), x1, x2

    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros(h_bins * s_bins, dtype=np.float32)

    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pitch = cv2.inRange(hsv_crop, PITCH_HSV_LOW, PITCH_HSV_HIGH)
    non_pitch_mask = cv2.bitwise_not(pitch)
    hist = cv2.calcHist(
        [hsv_crop], [0, 1], non_pitch_mask,
        [h_bins, s_bins], [0, 180, 0, 256],
    )
    hist = hist.flatten().astype(np.float32)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def classify_teams(histograms: list[np.ndarray], n_clusters: int = 3) -> list[int]:
    """Cluster jersey histograms into n_clusters groups using K-means.

    By convention, clusters are relabelled so that:
        label 0 = largest cluster   (Team A)
        label 1 = second largest    (Team B)
        label 2 = smallest          (Other — keepers / referees / mis-detections)

    Args:
        histograms: List of normalized histogram arrays.
        n_clusters: Desired number of clusters (default 3). Falls back to fewer
            clusters automatically when there are not enough input histograms.

    Returns:
        List of team labels in {0, 1, 2}, one per input histogram.
    """
    n = len(histograms)
    if n == 0:
        return []
    if n == 1:
        return [0]

    features = np.array(histograms, dtype=np.float32)
    k = min(n_clusters, n)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(features)

    counts = np.bincount(raw_labels, minlength=k)
    # Map original cluster id -> rank (largest=0, second=1, third=2)
    order = np.argsort(-counts)
    remap = {int(old): new for new, old in enumerate(order)}
    return [remap[int(lbl)] for lbl in raw_labels]


# Team colors for visualization (BGR format)
TEAM_COLORS = {
    0: (0, 0, 255),      # Red for Team A
    1: (255, 165, 0),    # Blue-ish for Team B
    2: (0, 255, 255),    # Yellow for Other (keeper/referee/etc.)
}


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict],
    team_labels: list[int],
    smoothed_counts: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Draw bounding boxes and team player counts on a frame.

    Args:
        frame: BGR image
        detections: List of dicts with 'bbox' and 'confidence'
        team_labels: List of team labels in {0,1,2}, one per detection
        smoothed_counts: Optional (team_a, team_b, other) smoothed counts for overlay

    Returns:
        Annotated copy of the frame.
    """
    annotated = frame.copy()
    label_names = {0: "T1", 1: "T2", 2: "OTH"}

    team_counts = {0: 0, 1: 0, 2: 0}
    for det, team in zip(detections, team_labels):
        x1, y1, x2, y2 = det["bbox"]
        color = TEAM_COLORS.get(team, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{label_names.get(team, '?')} {det['confidence']:.2f}"
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        team_counts[team] = team_counts.get(team, 0) + 1

    if smoothed_counts is not None:
        a, b, o = smoothed_counts
    else:
        a, b, o = team_counts[0], team_counts[1], team_counts[2]
    count_text = f"Team A: {a}  |  Team B: {b}  |  Other: {o}"
    cv2.putText(annotated, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return annotated
