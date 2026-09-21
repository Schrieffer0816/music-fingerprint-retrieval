"""Frame distance and ordinary DTW helpers.

The functions in this module compare two complete feature sequences. They do
not implement subsequence DTW: both sequences are aligned from their first
frame to their last frame.
"""

import numpy as np

try:
    from numba import njit, prange
except Exception:  # pragma: no cover - the fallback is tested without Numba.
    njit = None
    prange = None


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


def mean_frame_cosine_distance(query_features, reference_features):
    """Return the mean cosine distance for corresponding frames.

    Unlike ordinary DTW, this baseline does not warp time. The two feature
    sequences must have the same number of frames; frame ``i`` in the query
    is compared directly with frame ``i`` in the reference. The result is the
    average of those frame-level cosine distances.
    """
    query = _check_feature_matrix(query_features, "query_features")
    reference = _check_feature_matrix(reference_features, "reference_features")
    if query.shape[0] != reference.shape[0]:
        raise ValueError("query and reference must have the same number of bins")
    if query.shape[1] != reference.shape[1]:
        raise ValueError(
            "query and reference must have the same number of frames"
        )

    query_norm = np.linalg.norm(query, axis=0)
    reference_norm = np.linalg.norm(reference, axis=0)
    denominator = query_norm * reference_norm
    dot_products = np.sum(query * reference, axis=0)
    similarity = np.zeros_like(dot_products, dtype=np.float32)
    np.divide(dot_products, denominator, out=similarity, where=denominator != 0)

    both_zero = (query_norm == 0) & (reference_norm == 0)
    similarity[both_zero] = 1.0
    similarity = np.clip(similarity, -1.0, 1.0)
    return float(np.mean(1.0 - similarity))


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

    @njit(parallel=True, cache=True)
    def _dtw_numba_batch_score(distances):
        """Run ordinary DTW for a batch of distance matrices in parallel."""
        batch_size, query_frames, reference_frames = distances.shape
        total_costs = np.empty(batch_size, dtype=np.float64)
        path_lengths = np.empty(batch_size, dtype=np.int32)

        for batch_index in prange(batch_size):
            total_cost, path_length = _dtw_numba_score(
                distances[batch_index]
            )
            total_costs[batch_index] = total_cost
            path_lengths[batch_index] = path_length

        return total_costs, path_lengths

    @njit(cache=True)
    def _dtw_numba_feature_pair(query, reference):
        """Build one cosine-distance matrix and run ordinary DTW."""
        query_bins, query_frames = query.shape
        reference_bins, reference_frames = reference.shape
        if query_bins != reference_bins:
            raise ValueError("query and reference must have the same number of bins")

        query_norms = np.empty(query_frames, dtype=np.float32)
        reference_norms = np.empty(reference_frames, dtype=np.float32)
        for query_index in range(query_frames):
            norm = np.float32(0.0)
            for bin_index in range(query_bins):
                value = query[bin_index, query_index]
                norm += value * value
            query_norms[query_index] = np.sqrt(norm)
        for reference_index in range(reference_frames):
            norm = np.float32(0.0)
            for bin_index in range(reference_bins):
                value = reference[bin_index, reference_index]
                norm += value * value
            reference_norms[reference_index] = np.sqrt(norm)

        distances = np.empty(
            (query_frames, reference_frames), dtype=np.float32
        )
        for query_index in range(query_frames):
            for reference_index in range(reference_frames):
                denominator = (
                    query_norms[query_index] * reference_norms[reference_index]
                )
                if denominator == 0:
                    similarity = 1.0 if (
                        query_norms[query_index] == 0
                        and reference_norms[reference_index] == 0
                    ) else 0.0
                else:
                    dot_product = np.float32(0.0)
                    for bin_index in range(query_bins):
                        dot_product += (
                            query[bin_index, query_index]
                            * reference[bin_index, reference_index]
                        )
                    similarity = dot_product / denominator
                    if similarity < -1.0:
                        similarity = -1.0
                    elif similarity > 1.0:
                        similarity = 1.0
                distances[query_index, reference_index] = 1.0 - similarity

        return _dtw_numba_score(distances)

    @njit(parallel=True, cache=True)
    def _dtw_numba_feature_batch(query, references):
        """Run feature-to-feature DTW for a batch in parallel."""
        batch_size = references.shape[0]
        total_costs = np.empty(batch_size, dtype=np.float64)
        path_lengths = np.empty(batch_size, dtype=np.int32)
        for batch_index in prange(batch_size):
            total_cost, path_length = _dtw_numba_feature_pair(
                query, references[batch_index]
            )
            total_costs[batch_index] = total_cost
            path_lengths[batch_index] = path_length
        return total_costs, path_lengths

    @njit(parallel=True, cache=True)
    def _mean_cosine_numba_feature_batch(query, references):
        """Compare corresponding frames for a batch of references."""
        batch_size, reference_bins, reference_frames = references.shape
        query_frames = query.shape[1]
        scores = np.empty(batch_size, dtype=np.float64)
        for batch_index in prange(batch_size):
            total_distance = 0.0
            for frame_index in range(reference_frames):
                query_norm = 0.0
                reference_norm = 0.0
                dot_product = 0.0
                for bin_index in range(reference_bins):
                    query_value = float(query[bin_index, frame_index])
                    reference_value = float(
                        references[batch_index, bin_index, frame_index]
                    )
                    query_norm += query_value * query_value
                    reference_norm += reference_value * reference_value
                    dot_product += query_value * reference_value
                query_norm = np.sqrt(query_norm)
                reference_norm = np.sqrt(reference_norm)
                denominator = query_norm * reference_norm
                if denominator == 0.0:
                    similarity = 1.0 if (
                        query_norm == 0.0 and reference_norm == 0.0
                    ) else 0.0
                else:
                    similarity = dot_product / denominator
                    if similarity < -1.0:
                        similarity = -1.0
                    elif similarity > 1.0:
                        similarity = 1.0
                total_distance += 1.0 - similarity
            scores[batch_index] = total_distance / query_frames
        return scores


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


def batched_ordinary_dtw(query_features, reference_features, backend="auto"):
    """Compare one query sequence with several reference sequences.

    ``reference_features`` must have shape ``(batch, bins, frames)``. The
    returned list has one ordinary-DTW result per reference sequence. With
    Numba available, the independent DTW recurrences run in parallel; the
    result and tie rule are the same as repeated calls to ``ordinary_dtw``.
    This function does not return alignment paths because retrieval only needs
    the score and path length.
    """
    query = _check_feature_matrix(query_features, "query_features")
    references = np.asarray(reference_features, dtype=np.float32)
    if references.ndim == 2:
        references = references[None, :, :]
    if references.ndim != 3 or references.shape[0] == 0:
        raise ValueError(
            "reference_features must contain one or more two-dimensional matrices"
        )
    if references.shape[1] != query.shape[0]:
        raise ValueError("query and reference must have the same number of bins")
    if references.shape[2] == 0:
        raise ValueError("reference_features must contain at least one frame")
    if not np.isfinite(references).all():
        raise ValueError("reference_features contains non-finite values")
    if backend not in {"auto", "numba", "python"}:
        raise ValueError("backend must be auto, numba, or python")
    if backend == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("Numba is not installed")

    use_numba = NUMBA_AVAILABLE and backend in {"auto", "numba"}
    if use_numba:
        total_costs, path_lengths = _dtw_numba_feature_batch(query, references)
    else:
        results = [
            ordinary_dtw(query, reference, backend="python")
            for reference in references
        ]
        return results

    return [
        _make_dtw_result(total_cost, path_length)
        for total_cost, path_length in zip(total_costs, path_lengths)
    ]


def batched_mean_frame_cosine_distance(
    query_features, reference_features, backend="auto"
):
    """Compare corresponding frames with mean cosine distance.

    ``reference_features`` must have shape ``(batch, bins, frames)``. The
    returned list uses the same score fields as ordinary DTW so the existing
    work-level aggregation can be reused. ``dtw_score`` contains the mean
    cosine distance and ``path_length`` is the number of directly compared
    frame pairs; no alignment path is computed.
    """
    query = _check_feature_matrix(query_features, "query_features")
    references = np.asarray(reference_features, dtype=np.float32)
    if references.ndim == 2:
        references = references[None, :, :]
    if references.ndim != 3 or references.shape[0] == 0:
        raise ValueError(
            "reference_features must contain one or more two-dimensional matrices"
        )
    if references.shape[1] != query.shape[0]:
        raise ValueError("query and reference must have the same number of bins")
    if references.shape[2] != query.shape[1]:
        raise ValueError("query and reference must have the same number of frames")
    if not np.isfinite(references).all():
        raise ValueError("reference_features contains non-finite values")
    if backend not in {"auto", "numba", "python"}:
        raise ValueError("backend must be auto, numba, or python")
    if backend == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("Numba is not installed")

    use_numba = NUMBA_AVAILABLE and backend in {"auto", "numba"}
    if use_numba:
        scores = _mean_cosine_numba_feature_batch(query, references)
    else:
        scores = np.asarray(
            [mean_frame_cosine_distance(query, reference) for reference in references],
            dtype=np.float64,
        )

    frame_count = query.shape[1]
    return [
        _make_dtw_result(score * frame_count, frame_count)
        for score in scores
    ]
