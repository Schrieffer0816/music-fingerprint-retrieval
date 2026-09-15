"""Chroma summary features and work-level coarse screening helpers."""

import math
from statistics import median

import numpy as np


CHROMA_BINS = 12
SUMMARY_DIMENSION = 24


def summarize_chroma(chroma):
    """Compress a ``(12, frames)`` Chroma matrix to 24 values.

    The first 12 values are frame-wise means and the last 12 values are
    frame-wise standard deviations. This summary is used only for candidate
    screening; the selected candidates still use frame-level DTW later.
    """
    matrix = np.asarray(chroma, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != CHROMA_BINS or matrix.shape[1] == 0:
        raise ValueError("chroma must have shape (12, frames)")
    if not np.isfinite(matrix).all():
        raise ValueError("chroma contains non-finite values")
    summary = np.concatenate(
        [matrix.mean(axis=1), matrix.std(axis=1)]
    ).astype(np.float32)
    if summary.shape != (SUMMARY_DIMENSION,) or not np.isfinite(summary).all():
        raise ValueError("invalid Chroma summary")
    return summary


def summary_distance(left, right):
    """Return Euclidean distance between two 24-dimensional summaries."""
    first = np.asarray(left, dtype=np.float32)
    second = np.asarray(right, dtype=np.float32)
    if first.shape != (SUMMARY_DIMENSION,) or second.shape != (SUMMARY_DIMENSION,):
        raise ValueError("Chroma summaries must have 24 dimensions")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Chroma summaries contain non-finite values")
    return float(np.linalg.norm(first - second))


def _number(value, default=math.inf):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rank_query_work_candidates(
    query_rows,
    reference_rows,
    summaries,
    top_k=None,
):
    """Rank reference works for one query track using Chroma summaries.

    For each query segment and reference track, only the nearest reference
    segment is kept. The distances for a track are then combined with their
    median, and each work keeps its best reference track. This mirrors the
    grouping used by the DTW baseline while avoiding frame-level DTW calls.

    ``summaries`` maps every segment ID to a 24-dimensional Chroma summary.
    Set ``top_k`` to ``None`` to return all ranked works.
    """
    if not query_rows:
        raise ValueError("query_rows must not be empty")
    if not reference_rows:
        raise ValueError("reference_rows must not be empty")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    query_track_ids = {row.get("track_id", "") for row in query_rows}
    if len(query_track_ids) != 1 or "" in query_track_ids:
        raise ValueError("query_rows must contain one non-empty track_id")
    for row in query_rows + reference_rows:
        segment_id = row.get("segment_id", "")
        if segment_id not in summaries:
            raise ValueError("missing Chroma summary: " + segment_id)

    best_by_segment_track = {}
    for query_row in query_rows:
        query_summary = summaries[query_row["segment_id"]]
        for reference_row in reference_rows:
            distance = summary_distance(
                query_summary, summaries[reference_row["segment_id"]]
            )
            key = (query_row["segment_id"], reference_row["track_id"])
            current = best_by_segment_track.get(key)
            candidate = (distance, query_row, reference_row)
            if current is None or (distance, reference_row["segment_id"]) < (
                current[0],
                current[2]["segment_id"],
            ):
                best_by_segment_track[key] = candidate

    rows_by_track = {}
    for (_, reference_track_id), (distance, query_row, reference_row) in best_by_segment_track.items():
        rows_by_track.setdefault(reference_track_id, []).append(
            (distance, query_row, reference_row)
        )

    track_results = []
    for reference_track_id, matches in rows_by_track.items():
        matches.sort(
            key=lambda item: (
                _number(item[2].get("start_seconds")),
                item[2].get("segment_id", ""),
            )
        )
        distances = [item[0] for item in matches]
        best_distance, best_query, best_reference = min(
            matches,
            key=lambda item: (item[0], item[2].get("segment_id", "")),
        )
        track_results.append(
            {
                "reference_work_id": best_reference["work_id"],
                "reference_track_id": reference_track_id,
                "coarse_score": median(distances),
                "best_segment_score": best_distance,
                "best_query_segment_id": best_query["segment_id"],
                "best_reference_segment_id": best_reference["segment_id"],
                "best_reference_start_seconds": best_reference.get(
                    "start_seconds", ""
                ),
                "matched_segment_count": len(matches),
            }
        )

    reference_segment_counts = {}
    for row in reference_rows:
        reference_segment_counts[row["work_id"]] = (
            reference_segment_counts.get(row["work_id"], 0) + 1
        )

    best_by_work = {}
    for result in track_results:
        work_id = result["reference_work_id"]
        current = best_by_work.get(work_id)
        current_key = (result["coarse_score"], result["reference_track_id"])
        if current is None or current_key < (
            current["coarse_score"],
            current["reference_track_id"],
        ):
            best_by_work[work_id] = dict(result)

    ranked = []
    for rank, result in enumerate(
        sorted(
            best_by_work.values(),
            key=lambda item: (item["coarse_score"], item["reference_work_id"]),
        ),
        start=1,
    ):
        item = dict(result)
        item["candidate_rank"] = rank
        item["query_track_id"] = next(iter(query_track_ids))
        item["query_work_id"] = query_rows[0].get("work_id", "")
        item["query_split"] = query_rows[0].get("split", "")
        item["query_segment_count"] = len(
            {row["segment_id"] for row in query_rows}
        )
        item["reference_segment_count"] = reference_segment_counts[
            item["reference_work_id"]
        ]
        item["is_true_work"] = (
            "1"
            if item["query_work_id"]
            and item["query_work_id"] == item["reference_work_id"]
            else ""
        )
        ranked.append(item)

    if top_k is None:
        return ranked
    return ranked[:top_k]
