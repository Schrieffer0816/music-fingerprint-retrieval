"""Experimental signed changes in Chroma for the fixed-interval benchmark."""

import numpy as np

from src.dtw import frame_cosine_distance


def chroma_delta(chroma, half_window=1):
    """Return centered differences with repeated edge frames.

    Delta[t] = (Chroma[t+h] - Chroma[t-h]) / (2*h).
    Positive values mean rising pitch-class energy, negative values falling
    energy. Very small vectors are set to zero before cosine normalization.
    The input is already frame-wise normalized Chroma. This is a change in
    pitch-class energy, not a measured note onset or a melodic transcription.
    """
    matrix = np.asarray(chroma, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != 12 or matrix.shape[1] == 0:
        raise ValueError("chroma must have shape (12, nonzero_frames)")
    if not np.isfinite(matrix).all():
        raise ValueError("chroma must be finite")
    if not isinstance(half_window, int) or half_window < 1:
        raise ValueError("half_window must be a positive integer")
    padded = np.pad(matrix, ((0, 0), (half_window, half_window)), mode="edge")
    delta = (padded[:, 2 * half_window:] - padded[:, :-2 * half_window]) / (2 * half_window)
    delta[:, np.linalg.norm(delta, axis=0) < 1e-6] = 0
    return np.asarray(delta, dtype=np.float32)


def delta_distance(query_chroma, reference_chroma, half_window=1):
    """Map signed cosine distance from [0,2] to [0,1].

    Two zero delta vectors have distance 0; one zero vector has distance 0.5.
    Each nonzero delta is compared by direction, not by its magnitude.
    """
    return frame_cosine_distance(
        chroma_delta(query_chroma, half_window),
        chroma_delta(reference_chroma, half_window),
    ) / 2


def combine_distances(chroma_cost, delta_cost, delta_weight):
    """Combine two [0,1] costs without changing DTW or its normalization."""
    if not 0 <= delta_weight <= 1:
        raise ValueError("delta_weight must be between zero and one")
    if chroma_cost.shape != delta_cost.shape:
        raise ValueError("distance matrices must have the same shape")
    return np.asarray(
        (1 - delta_weight) * chroma_cost + delta_weight * delta_cost,
        dtype=np.float32,
    )
