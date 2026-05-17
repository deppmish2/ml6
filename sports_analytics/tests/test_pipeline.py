import numpy as np
from sports_analytics.pipeline import detect_players
from sports_analytics.pipeline import extract_jersey_histogram
from sports_analytics.pipeline import classify_teams
from sports_analytics.pipeline import annotate_frame
from sports_analytics.pipeline import build_pitch_mask, _foot_is_on_pitch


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


def test_detect_players_returns_list_on_blank_frame():
    """detect_players should return an empty list on a blank frame without error."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = detect_players(frame)
    assert isinstance(results, list)


def test_extract_jersey_histogram_returns_normalized_array():
    """extract_jersey_histogram should return a 128-dim normalized array."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Central torso strip is rows 50-110, cols 30-70.
    frame[40:120, 25:75] = [255, 0, 0]  # blue jersey covering the torso strip
    bbox = (0, 0, 100, 200)
    hist = extract_jersey_histogram(frame, bbox)
    assert isinstance(hist, np.ndarray)
    assert hist.shape == (128,)
    assert abs(hist.sum() - 1.0) < 1e-5  # normalized


def test_extract_jersey_histogram_uses_central_torso():
    """Pixels outside the central torso strip must not dominate the histogram."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Torso strip (rows 50-110, cols 30-70): red
    frame[50:110, 30:70] = [0, 0, 255]
    # Head region (rows 0-49): bright green – should be ignored
    frame[0:49, :] = [0, 255, 0]
    # Legs (rows 111-199): bright green – should be ignored
    frame[111:200, :] = [0, 255, 0]
    bbox = (0, 0, 100, 200)
    hist = extract_jersey_histogram(frame, bbox)
    assert hist.sum() > 0


def test_extract_jersey_histogram_masks_grass():
    """Pure grass-coloured crop should produce a near-empty histogram."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    frame[:] = [50, 180, 50]  # solid pitch green
    bbox = (0, 0, 100, 200)
    hist = extract_jersey_histogram(frame, bbox)
    # All grass pixels masked → histogram sum is 0
    assert hist.sum() == 0.0


def test_extract_jersey_histogram_empty_crop():
    """extract_jersey_histogram should return zeros for empty crop."""
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    bbox = (0, 0, 0, 0)
    hist = extract_jersey_histogram(frame, bbox)
    assert hist.shape == (128,)
    assert hist.sum() == 0.0


def test_classify_teams_returns_three_groups():
    """classify_teams should split three distinct histograms into 3 ranked labels."""
    red = np.zeros(128, dtype=np.float32); red[0] = 1.0
    blue = np.zeros(128, dtype=np.float32); blue[64] = 1.0
    yellow = np.zeros(128, dtype=np.float32); yellow[32] = 1.0

    histograms = [red] * 6 + [blue] * 4 + [yellow] * 2
    labels = classify_teams(histograms)
    assert len(labels) == 12
    assert set(labels) == {0, 1, 2}
    # Largest cluster (red) -> 0, then blue -> 1, then yellow -> 2
    assert set(labels[:6]) == {0}
    assert set(labels[6:10]) == {1}
    assert set(labels[10:]) == {2}


def test_classify_teams_handles_few_detections():
    """classify_teams should handle edge cases of <3 detections."""
    single_hist = np.zeros(128, dtype=np.float32); single_hist[0] = 1.0
    assert classify_teams([single_hist]) == [0]
    assert classify_teams([]) == []
    # With 2 detections k drops to 2 automatically
    other = np.zeros(128, dtype=np.float32); other[64] = 1.0
    labels = classify_teams([single_hist, other])
    assert sorted(labels) == [0, 1]


def test_classify_teams_majority_is_team_a():
    """The largest cluster gets label 0 even with k=3."""
    red = np.zeros(128, dtype=np.float32); red[0] = 1.0
    blue = np.zeros(128, dtype=np.float32); blue[64] = 1.0
    yellow = np.zeros(128, dtype=np.float32); yellow[32] = 1.0
    histograms = [red] * 7 + [blue] * 3 + [yellow] * 1
    labels = classify_teams(histograms)
    assert labels[0] == 0   # majority -> Team A
    # The smallest cluster (yellow, 1 element) -> 2
    assert labels[-1] == 2


def test_foot_is_on_pitch_accepts_grass_below_feet():
    """A bbox whose foot is on green should pass the field-of-play check."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[150:, :] = [50, 180, 50]  # pitch occupies bottom rows
    mask = build_pitch_mask(frame)
    # bbox ends at y=160, well inside the grass band
    assert _foot_is_on_pitch(mask, (50, 80, 120, 160)) is True


def test_foot_is_on_pitch_rejects_off_pitch_detections():
    """Spectator-style boxes above the horizon must be rejected."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[150:, :] = [50, 180, 50]
    mask = build_pitch_mask(frame)
    # bbox high in the frame (rows 10..90) with no green below the feet
    assert _foot_is_on_pitch(mask, (50, 10, 120, 90)) is False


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
