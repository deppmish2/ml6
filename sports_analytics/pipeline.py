import numpy as np
import cv2
from sklearn.cluster import KMeans
from ultralytics import YOLO

# Load model once at module level
_model = None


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


# Team colors for visualization (BGR format)
TEAM_COLORS = {
    0: (0, 0, 255),    # Red for Team A
    1: (255, 165, 0),  # Blue-ish for Team B
}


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
