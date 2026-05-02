import numpy as np


def smooth_counts(raw: list[int], window: int = 5) -> list[int]:
    """Apply centered rolling average to a list of counts.

    Uses partial windows at edges (min_periods=1 behavior).

    Args:
        raw: List of integer counts per frame.
        window: Rolling window size (default 5).

    Returns:
        List of smoothed integer counts, same length as input.
    """
    if not raw:
        return []
    arr = np.array(raw, dtype=np.float64)
    n = len(arr)
    smoothed = np.empty(n, dtype=np.float64)
    half = window // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        smoothed[i] = arr[start:end].mean()
    return [int(round(v)) for v in smoothed]


def generate_summary(csv_rows: list[dict], fps: float) -> str:
    """Generate a text summary of frame statistics.

    Args:
        csv_rows: List of row dicts with smoothed count fields.
        fps: Video frames per second.

    Returns:
        Multi-line summary string.
    """
    if not csv_rows:
        return "No frames processed."

    n_frames = len(csv_rows)
    duration = n_frames / fps if fps > 0 else 0.0

    team_a = [r["team_a_smoothed"] for r in csv_rows]
    team_b = [r["team_b_smoothed"] for r in csv_rows]
    total = [r["total_smoothed"] for r in csv_rows]

    lines = [
        "--- Summary ---",
        f"Frames processed: {n_frames}",
        f"Video duration: {duration:.1f}s",
        "",
        f"Team A — Avg: {np.mean(team_a):.1f}, Min: {min(team_a)}, Max: {max(team_a)}, Std: {np.std(team_a):.1f}",
        f"Team B — Avg: {np.mean(team_b):.1f}, Min: {min(team_b)}, Max: {max(team_b)}, Std: {np.std(team_b):.1f}",
        f"Total  — Avg: {np.mean(total):.1f}, Min: {min(total)}, Max: {max(total)}, Std: {np.std(total):.1f}",
        "",
    ]

    # Detect significant distribution shifts (>30% ratio change over 2 seconds)
    shift_window = int(fps * 2) if fps > 0 else 20
    shifts = []
    for i in range(shift_window, n_frames):
        total_now = total[i]
        total_prev = total[i - shift_window]
        if total_prev > 0 and total_now > 0:
            ratio_now = team_a[i] / total_now
            ratio_prev = team_a[i - shift_window] / total_prev
            if abs(ratio_now - ratio_prev) > 0.3:
                t = csv_rows[i]["timestamp"]
                shifts.append(f"  t={t}s: Team A ratio {ratio_prev:.0%} -> {ratio_now:.0%}")

    if shifts:
        lines.append("Significant distribution shifts:")
        lines.extend(shifts[:20])
    else:
        lines.append("No significant distribution shifts detected.")

    return "\n".join(lines)
