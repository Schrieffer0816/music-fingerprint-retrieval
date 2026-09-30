"""Experimental DTW with an explicit cost for frames crossed by a long step.

Rows are query frames and columns are reference frames. A query frame has
total weight one, so the final cost is divided by the number of query frames.

For a step ending at (i, j), covered-frame costs are:
  (1, 1): C[i, j]
  (2, 1): (C[i-1, j-1] + C[i-1, j]) / 2 + C[i, j]
  (1, 2): (C[i, j-1] + C[i, j]) / 2

The middle query frame in (2, 1) is compared with both neighboring reference
frames. For (1, 2), one query frame is compared with two reference frames.
These are explicit interpolation choices, not a proven best matching model.
The first aligned pair contributes its local cost once.

``landing_only`` keeps the old destination-cell recurrence for comparison.
Neither mode changes the ordinary DTW used by the main retrieval pipeline.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _accumulate(cost, subsequence, covered_frames):
    query_frames, reference_frames = cost.shape
    accumulated = np.full(cost.shape, np.inf, dtype=np.float64)
    previous = np.zeros(cost.shape, dtype=np.uint8)
    accumulated[0, 0] = cost[0, 0]
    if subsequence:
        for j in range(1, reference_frames):
            accumulated[0, j] = cost[0, j]

    for i in range(1, query_frames):
        for j in range(1, reference_frames):
            best = accumulated[i - 1, j - 1] + cost[i, j]
            step = 1  # (1, 1)
            if j >= 2:
                added = cost[i, j]
                if covered_frames:
                    added = (float(cost[i, j - 1]) + cost[i, j]) / 2
                candidate = accumulated[i - 1, j - 2] + added
                if candidate < best:
                    best, step = candidate, 2  # (1, 2)
            if i >= 2:
                added = float(cost[i, j])
                if covered_frames:
                    added += (float(cost[i - 1, j - 1]) + cost[i - 1, j]) / 2
                candidate = accumulated[i - 2, j - 1] + added
                if candidate < best:
                    best, step = candidate, 3  # (2, 1)
            accumulated[i, j] = best
            previous[i, j] = step

    end = reference_frames - 1
    if subsequence:
        end = int(np.argmin(accumulated[-1]))
    return float(accumulated[-1, end]), end, previous


@njit(cache=True)
def _score_only(cost, covered_frames):
    """Use three rows when only the best subsequence score is needed."""
    query_frames, reference_frames = cost.shape
    two_rows_back = np.full(reference_frames, np.inf, dtype=np.float64)
    previous = np.asarray(cost[0], dtype=np.float64).copy()
    for i in range(1, query_frames):
        current = np.full(reference_frames, np.inf, dtype=np.float64)
        for j in range(1, reference_frames):
            best = previous[j - 1] + cost[i, j]
            if j >= 2:
                added = cost[i, j]
                if covered_frames:
                    added = (float(cost[i, j - 1]) + cost[i, j]) / 2
                candidate = previous[j - 2] + added
                if candidate < best:
                    best = candidate
            if i >= 2:
                added = float(cost[i, j])
                if covered_frames:
                    added += (float(cost[i - 1, j - 1]) + cost[i - 1, j]) / 2
                candidate = two_rows_back[j - 1] + added
                if candidate < best:
                    best = candidate
            current[j] = best
        two_rows_back, previous = previous, current
    return float(np.min(previous)) / query_frames


def score_cost_matrix(distances, step_cost="covered_frames"):
    """Return an exact subsequence score without storing a path.

    Use align_cost_matrix once more for the winning shift if an interval or
    path is needed. Both functions use the same recurrence and normalization.
    """
    cost = np.asarray(distances, dtype=np.float32)
    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError("distances must be a non-empty two-dimensional matrix")
    if not np.isfinite(cost).all() or np.any(cost < 0):
        raise ValueError("distances must be finite and non-negative")
    if step_cost not in ("covered_frames", "landing_only"):
        raise ValueError("step_cost must be covered_frames or landing_only")
    score = _score_only(cost, step_cost == "covered_frames")
    if not np.isfinite(score):
        raise ValueError("No complete alignment exists with the allowed steps")
    return score


@njit(cache=True)
def _score_chroma_rolling(query, reference, query_norms, reference_norms, distance_scale):
    """Compute cosine costs and subsequence DTW with only rolling rows."""
    n = query.shape[1]
    m = reference.shape[1]
    prev2 = np.full(m, np.inf, dtype=np.float64)
    prev1 = np.full(m, np.inf, dtype=np.float64)
    current = np.full(m, np.inf, dtype=np.float64)
    cost_prev = np.zeros(m, dtype=np.float32)
    cost_current = np.zeros(m, dtype=np.float32)

    for i in range(n):
        current[:] = np.inf
        for j in range(m):
            dot = np.float32(0.0)
            for k in range(query.shape[0]):
                dot += query[k, i] * reference[k, j]
            denominator = query_norms[i] * reference_norms[j]
            if denominator == 0.0:
                similarity = 1.0 if query_norms[i] == 0.0 and reference_norms[j] == 0.0 else 0.0
            else:
                similarity = dot / denominator
            similarity = min(1.0, max(-1.0, similarity))
            cost = np.float32(distance_scale * (1.0 - similarity))
            cost_current[j] = cost
            if i == 0:
                current[j] = cost
            elif j > 0:
                best = prev1[j - 1] + cost
                if j >= 2:
                    candidate = prev1[j - 2] + (float(cost_current[j - 1]) + cost) / 2.0
                    if candidate < best:
                        best = candidate
                if i >= 2:
                    candidate = prev2[j - 1] + (float(cost_prev[j - 1]) + cost_prev[j]) / 2.0 + cost
                    if candidate < best:
                        best = candidate
                current[j] = best
        prev2, prev1, current = prev1, current, prev2
        cost_prev, cost_current = cost_current, cost_prev

    end = int(np.argmin(prev1))
    return float(prev1[end]) / n, end


def score_chroma_rolling(query_chroma, reference_chroma, distance_scale=1.0):
    """Score one pair of frame features without a full distance matrix.

    The recurrence and query-frame normalization match ``score_cost_matrix``
    with ``covered_frames``. ``distance_scale`` scales every local cosine
    cost, useful for keeping signed-feature distances within [0, 1].
    """
    query = np.ascontiguousarray(query_chroma, dtype=np.float32)
    reference = np.ascontiguousarray(reference_chroma, dtype=np.float32)
    if (query.ndim != 2 or reference.ndim != 2 or query.shape[0] == 0
            or query.shape[0] != reference.shape[0]):
        raise ValueError("Feature matrices must have matching shape (bins, frames)")
    if query.shape[1] == 0 or reference.shape[1] == 0:
        raise ValueError("Feature matrices cannot be empty")
    if not np.isfinite(query).all() or not np.isfinite(reference).all():
        raise ValueError("Feature matrices must be finite")
    if not np.isfinite(distance_scale) or distance_scale <= 0:
        raise ValueError("distance_scale must be positive and finite")
    query_norms = np.linalg.norm(query, axis=0).astype(np.float32)
    reference_norms = np.linalg.norm(reference, axis=0).astype(np.float32)
    score, end = _score_chroma_rolling(
        query, reference, query_norms, reference_norms, float(distance_scale)
    )
    if not np.isfinite(score):
        raise ValueError("No complete alignment exists with the allowed steps")
    return score, end


def align_cost_matrix(distances, subsequence=True, step_cost="covered_frames"):
    """Return cost and a forward path; never swap query and reference axes.

    Subsequence mode covers the whole query and allows free reference start
    and end. Fixed mode covers both sequences from their first to last frame.
    Both modes allow only (1,1), (1,2), and (2,1) steps.
    """
    cost = np.asarray(distances, dtype=np.float32)
    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError("distances must be a non-empty two-dimensional matrix")
    if not np.isfinite(cost).all() or np.any(cost < 0):
        raise ValueError("distances must be finite and non-negative")
    if step_cost not in ("covered_frames", "landing_only"):
        raise ValueError("step_cost must be covered_frames or landing_only")

    total, end, previous = _accumulate(
        cost, bool(subsequence), step_cost == "covered_frames"
    )
    if not np.isfinite(total):
        raise ValueError("No complete alignment exists with the allowed steps")

    i, j = cost.shape[0] - 1, end
    path = [(i, j)]
    while i > 0:
        step = previous[i, j]
        if step == 1:
            i, j = i - 1, j - 1
        elif step == 2:
            i, j = i - 1, j - 2
        elif step == 3:
            i, j = i - 2, j - 1
        else:
            raise RuntimeError("Invalid alignment backtrace")
        path.append((i, j))
    path = np.asarray(path[::-1], dtype=np.int32)
    return {
        "accumulated_cost": total,
        "score": total / cost.shape[0],
        "normalization": "query_frames",
        "query_frames": cost.shape[0],
        "step_cost": step_cost,
        "path": path,
    }
