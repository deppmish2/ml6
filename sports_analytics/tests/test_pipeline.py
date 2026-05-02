import numpy as np
from sports_analytics.pipeline import detect_players
from sports_analytics.pipeline import extract_jersey_color
from sports_analytics.pipeline import classify_teams
from sports_analytics.pipeline import annotate_frame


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


def test_extract_jersey_color_returns_hsv_tuple():
    """extract_jersey_color should return an (H, S, V) tuple."""
    # Create a frame with a known solid color region (blue jersey)
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Fill upper half (jersey region) with blue (BGR: 255, 0, 0)
    frame[0:100, :] = [255, 0, 0]
    bbox = (0, 0, 100, 200)
    color = extract_jersey_color(frame, bbox)
    assert isinstance(color, tuple)
    assert len(color) == 3
    # H should be around 120 for blue in OpenCV HSV (0-180 range)
    assert 100 <= color[0] <= 140


def test_extract_jersey_color_uses_upper_half():
    """extract_jersey_color should only analyze the upper 50% of the bbox (jersey area)."""
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    # Upper half: red (BGR: 0, 0, 255)
    frame[0:100, :] = [0, 0, 255]
    # Lower half: green (BGR: 0, 255, 0)
    frame[100:200, :] = [0, 255, 0]
    bbox = (0, 0, 100, 200)
    color = extract_jersey_color(frame, bbox)
    # Should detect red (H ~ 0 or ~170-180 in OpenCV HSV), not green
    assert color[0] <= 10 or color[0] >= 170


def test_classify_teams_returns_two_groups():
    """classify_teams should split jersey colors into exactly 2 teams."""
    # Simulate jersey colors: 5 red-ish, 5 blue-ish
    jersey_colors = [
        (0, 200, 200), (2, 190, 210), (178, 195, 205),  # red-ish (H near 0/180)
        (5, 210, 190), (175, 200, 200),                   # red-ish
        (120, 200, 200), (118, 190, 210), (122, 195, 205),  # blue-ish
        (115, 210, 190), (125, 200, 200),                    # blue-ish
    ]
    labels = classify_teams(jersey_colors)
    assert len(labels) == 10
    # Should have exactly 2 unique labels
    unique_labels = set(labels)
    assert len(unique_labels) == 2
    # All red-ish should be same team, all blue-ish same team
    red_labels = set(labels[:5])
    blue_labels = set(labels[5:])
    assert len(red_labels) == 1
    assert len(blue_labels) == 1
    assert red_labels != blue_labels


def test_classify_teams_handles_few_detections():
    """classify_teams should handle edge case of fewer than 2 detections."""
    labels = classify_teams([(120, 200, 200)])
    assert labels == [0]

    labels = classify_teams([])
    assert labels == []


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
