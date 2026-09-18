"""Frame distance and ordinary DTW helpers.

The functions in this module compare two complete feature sequences. They do
not implement subsequence DTW: both sequences are aligned from their first
frame to their last frame.
"""

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - the fallback is tested without Numba.
    njit = None


NUMBA_AVAILABLE = njit is not None


def _check_feature_matrix(features, name):
    """Return a finite two-dimensional feature matrix."""
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(name + " must be a two-dimensional array")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(name + " must contain at least one bin and frame")
    if not np.isfinite(matrix).all():
        raise ValueError(name + " contains non-finite values")
    return matrix


def frame_cosine_distance(query_features, reference_features):
    """Return the cosine distance between every pair of feature frames.

    Feature matrices use the project convention ``(bins, frames)``. The
    returned matrix has shape ``(query_frames, reference_frames)``. A pair of
    zero vectors is treated as identical (distance 0); a zero and a non-zero
    vector have distance 1. This keeps silent frames finite and deterministic.
    """
    query = _check_feature_matrix(query_features, "query_features")
    reference = _check_feature_matrix(reference_features, "reference_features")
    if query.shape[0] != reference.shape[0]:
        raise ValueError("query and reference must have the same number of bins")

    query_norm = np.linalg.norm(query, axis=0)
    reference_norm = np.linalg.norm(reference, axis=0)
    denominator = query_norm[:, None] * reference_norm[None, :]

    dot_products = query.T @ reference
    similarity = np.zeros_like(dot_products, dtype=np.float32)
    np.divide(dot_products, denominator, out=similarity, where=denominator != 0)

    both_zero = (query_norm[:, None] == 0) & (reference_norm[None, :] == 0)
    similarity[both_zero] = 1.0
    similarity = np.clip(similarity, -1.0, 1.0)
    return np.asarray(1.0 - similarity, dtype=np.float32)


if NUMBA_AVAILABLE:

    @njit(cache=True)
    def _dtw_numba_score(distances):
        """Run the ordinary DTW recurrence with Numba."""
        query_frames, reference_frames = distances.shape
        previous_cost = np.full(reference_frames, np.inf, dtype=np.float64)
        previous_length = np.zeros(reference_frames, dtype=np.int32)

        for query_index in range(query_frames):
            current_cost = np.full(reference_frames, np.inf, dtype=np.float64)
            current_length = np.zeros(reference_frames, dtype=np.int32)
            for reference_index in range(reference_frames):
                local_cost = float(distances[query_index, reference_index])

                if query_index == 0 and reference_index == 0:
                    current_cost[reference_index] = local_cost
                    current_length[reference_index] = 1
                    continue

                if query_index == 0:
                    current_cost[reference_index] = (
                        local_cost + current_cost[reference_index - 1]
                    )
                    current_length[reference_index] = (
                        current_length[reference_index - 1] + 1
                    )
                    continue

                if reference_index == 0:
                    current_cost[reference_index] = (
                        local_cost + previous_cost[reference_index]
                    )
                    current_length[reference_index] = (
                        previous_length[reference_index] + 1
                    )
                    continue

                best_cost = previous_cost[reference_index - 1]
                best_length = previous_length[reference_index - 1]
                if previous_cost[reference_index] < best_cost:
                    best_cost = previous_cost[reference_index]
                    best_length = previous_length[reference_index]
                if current_cost[reference_index - 1] < best_cost:
                    best_cost = current_cost[reference_index - 1]
                    best_length = current_length[reference_index - 1]

                current_cost[reference_index] = local_cost + best_cost
                current_length[reference_index] = best_length + 1

            previous_cost = current_cost
            previous_length = current_length

        return previous_cost[-1], previous_length[-1]

    @njit(cache=True)
    def _dtw_numba_with_path(distances):
        """Run ordinary DTW with Numba and keep predecessor directions."""
        query_frames, reference_frames = distances.shape
        previous_cost = np.full(reference_frames, np.inf, dtype=np.float64)
        previous_length = np.zeros(reference_frames, dtype=np.int32)
        predecessors = np.zeros(
            (query_frames, reference_frames), dtype=np.uint8
        )

        for query_index in range(query_frames):
            current_cost = np.full(reference_frames, np.inf, dtype=np.float64)
            current_length = np.zeros(reference_frames, dtype=np.int32)
            for reference_index in range(reference_frames):
                local_cost = float(distances[query_index, reference_index])

                if query_index == 0 and reference_index == 0:
                    current_cost[reference_index] = local_cost
                    current_length[reference_index] = 1
                    continue

                if query_index == 0:
                    current_cost[reference_index] = (
                        local_cost + current_cost[reference_index - 1]
                    )
                    current_length[reference_index] = (
                        current_length[reference_index - 1] + 1
                    )
                    predecessors[query_index, reference_index] = 2
                    continue

                if reference_index == 0:
                    current_cost[reference_index] = (
                        local_cost + previous_cost[reference_index]
                    )
                    current_length[reference_index] = (
                        previous_length[reference_index] + 1
                    )
                    predecessors[query_index, reference_index] = 1
                    continue

                best_cost = previous_cost[reference_index - 1]
                best_length = previous_length[reference_index - 1]
                best_step = 0
                if previous_cost[reference_index] < best_cost:
                    best_cost = previous_cost[reference_index]
                    best_length = previous_length[reference_index]
                    best_step = 1
                if current_cost[reference_index - 1] < best_cost:
                    best_cost = current_cost[reference_index - 1]
                    best_length = current_length[reference_index - 1]
                    best_step = 2

                current_cost[reference_index] = local_cost + best_cost
                current_length[reference_index] = best_length + 1
                predecessors[query_index, reference_index] = best_step

            previous_cost = current_cost
            previous_length = current_length

        return previous_cost[-1], previous_length[-1], predecessors


def _make_dtw_result(total_cost, path_length, predecessors=None):
    """Build a public result and optionally reconstruct its alignment path."""
    total_cost = float(total_cost)
    path_length = int(path_length)
    if path_length <= 0 or not np.isfinite(total_cost):
        raise ValueError("DTW produced an invalid cost or path length")

    result = {
        "dtw_cost": total_cost,
        "dtw_score": total_cost / path_length,
        "path_length": path_length,
    }
    if predecessors is not None:
        query_frames, reference_frames = predecessors.shape
        path = []
        query_index = query_frames - 1
        reference_index = reference_frames - 1
        while True:
            path.append((query_index, reference_index))
            if query_index == 0 and reference_index == 0:
                break
            step = int(predecessors[query_index, reference_index])
            if step == 0:
                query_index -= 1
                reference_index -= 1
            elif step == 1:
                query_index -= 1
            else:
                reference_index -= 1
        path.reverse()
        result["alignment_path"] = path
    return result


def ordinary_dtw(
    query_features,
    reference_features,
    return_path=False,
    backend="auto",
):
    """Compare two complete feature sequences with ordinary DTW.

    The local frame distance is cosine distance. The result contains the raw
    accumulated cost, the cost divided by the number of alignment steps, and
    the alignment path length. Set ``return_path=True`` to also return the
    frame-index pairs in the best path. The path starts at the first frame of
    each sequence and ends at the last frame of each sequence. ``backend`` can
    be ``"auto"`` (use Numba when available), ``"numba"``, or ``"python"``.
    Both implementations use the same recurrence and tie rule.
    """
    distances = frame_cosine_distance(query_features, reference_features)
    if backend not in {"auto", "numba", "python"}:
        raise ValueError("backend must be auto, numba, or python")
    if backend == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("Numba is not installed")

    use_numba = NUMBA_AVAILABLE and backend in {"auto", "numba"}
    if use_numba:
        if return_path:
            total_cost, path_length, predecessors = _dtw_numba_with_path(
                distances
            )
            return _make_dtw_result(total_cost, path_length, predecessors)
        total_cost, path_length = _dtw_numba_score(distances)
        return _make_dtw_result(total_cost, path_length)

    query_frames, reference_frames = distances.shape

    previous_cost = np.full(reference_frames, np.inf, dtype=np.float64)
    previous_length = np.zeros(reference_frames, dtype=np.int32)
    predecessors = None
    if return_path:
        # 0 = diagonal, 1 = vertical, 2 = horizontal. A small matrix of
        # directions is enough to reconstruct the best path after scoring.
        predecessors = np.zeros(
            (query_frames, reference_frames), dtype=np.uint8
        )

    for query_index in range(query_frames):
        current_cost = np.full(reference_frames, np.inf, dtype=np.float64)
        current_length = np.zeros(reference_frames, dtype=np.int32)
        for reference_index in range(reference_frames):
            local_cost = float(distances[query_index, reference_index])

            if query_index == 0 and reference_index == 0:
                current_cost[reference_index] = local_cost
                current_length[reference_index] = 1
                continue

            if query_index == 0:
                current_cost[reference_index] = (
                    local_cost + current_cost[reference_index - 1]
                )
                current_length[reference_index] = (
                    current_length[reference_index - 1] + 1
                )
                if return_path:
                    predecessors[query_index, reference_index] = 2
                continue

            if reference_index == 0:
                current_cost[reference_index] = (
                    local_cost + previous_cost[reference_index]
                )
                current_length[reference_index] = (
                    previous_length[reference_index] + 1
                )
                if return_path:
                    predecessors[query_index, reference_index] = 1
                continue

            # Prefer a diagonal step when costs tie, then vertical, then
            # horizontal. The tie rule makes the result reproducible.
            best_cost = previous_cost[reference_index - 1]
            best_length = previous_length[reference_index - 1]
            best_step = 0
            if previous_cost[reference_index] < best_cost:
                best_cost = previous_cost[reference_index]
                best_length = previous_length[reference_index]
                best_step = 1
            if current_cost[reference_index - 1] < best_cost:
                best_cost = current_cost[reference_index - 1]
                best_length = current_length[reference_index - 1]
                best_step = 2

            current_cost[reference_index] = local_cost + best_cost
            current_length[reference_index] = best_length + 1
            if return_path:
                predecessors[query_index, reference_index] = best_step

        previous_cost = current_cost
        previous_length = current_length

    total_cost = float(previous_cost[-1])
    path_length = int(previous_length[-1])
    if path_length <= 0 or not np.isfinite(total_cost):
        raise ValueError("DTW produced an invalid cost or path length")

    result = {
        "dtw_cost": total_cost,
        "dtw_score": total_cost / path_length,
        "path_length": path_length,
    }
    if return_path:
        path = []
        query_index = query_frames - 1
        reference_index = reference_frames - 1
        while True:
            path.append((query_index, reference_index))
            if query_index == 0 and reference_index == 0:
                break
            step = int(predecessors[query_index, reference_index])
            if step == 0:
                query_index -= 1
                reference_index -= 1
            elif step == 1:
                query_index -= 1
            else:
                reference_index -= 1
        path.reverse()
        result["alignment_path"] = path
    return result
