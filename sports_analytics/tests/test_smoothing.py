import numpy as np
from sports_analytics.smoothing import smooth_counts, generate_summary


def test_smooth_counts_basic():
    """smooth_counts should apply rolling average over window."""
    raw = [10, 12, 8, 14, 6, 10, 12, 8, 14, 6]
    smoothed = smooth_counts(raw, window=5)
    assert len(smoothed) == len(raw)
    # Middle value (index 4): avg of [8, 14, 6, 10, 12] = 10
    assert smoothed[4] == 10


def test_smooth_counts_edges():
    """smooth_counts should handle edges with partial windows."""
    raw = [10, 20, 30]
    smoothed = smooth_counts(raw, window=5)
    assert len(smoothed) == 3
    for val in smoothed:
        assert isinstance(val, int)


def test_smooth_counts_single_frame():
    """smooth_counts should handle single frame."""
    smoothed = smooth_counts([5], window=5)
    assert smoothed == [5]


def test_smooth_counts_empty():
    """smooth_counts should handle empty input."""
    smoothed = smooth_counts([], window=5)
    assert smoothed == []


def test_generate_summary_content():
    """generate_summary should return a string with key stats."""
    csv_rows = []
    for i in range(100):
        csv_rows.append({
            "frame_number": i,
            "timestamp": f"{i * 0.1:.2f}",
            "team_a_count": 6,
            "team_b_count": 5,
            "total_players": 11,
            "team_a_smoothed": 6,
            "team_b_smoothed": 5,
            "total_smoothed": 11,
        })
    summary = generate_summary(csv_rows, fps=10.0)
    assert "Frames processed: 100" in summary
    assert "Team A" in summary
    assert "Team B" in summary
    assert "Avg" in summary


def test_generate_summary_empty():
    """generate_summary should handle empty input."""
    summary = generate_summary([], fps=10.0)
    assert "No frames" in summary
