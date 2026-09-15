"""Aggregate segment-level matches into work-level retrieval results."""

import json
import math
from statistics import median


OUTPUT_FIELDS = [
    "query_track_id",
    "query_work_id",
    "query_split",
    "query_segment_count",
    "matched_segment_count",
    "reference_work_id",
    "reference_track_id",
    "rank",
    "feature_name",
    "aggregate_dtw_score",
    "best_segment_score",
    "best_query_segment_id",
    "best_reference_segment_id",
    "best_reference_start_seconds",
    "segment_evidence",
    "query_elapsed_seconds",
]


def _number(value, default=math.inf):
    """Convert a CSV value to a number for sorting."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _match_sort_key(row):
    """Return a deterministic key for choosing the lower-cost match."""
    return (
        _number(row.get("dtw_score")),
        row.get("reference_segment_id", ""),
    )


def _segment_sort_key(row):
    """Sort evidence in the same order as the query audio."""
    return (
        _number(row.get("query_start_seconds")),
        row.get("query_segment_id", ""),
    )


def _evidence_row(row):
    """Keep the fields needed to trace a track-level aggregate."""
    evidence = {
        "query_segment_id": row.get("query_segment_id", ""),
        "query_start_seconds": row.get("query_start_seconds", ""),
        "reference_segment_id": row.get("reference_segment_id", ""),
        "reference_start_seconds": row.get("reference_start_seconds", ""),
        "dtw_score": _number(row.get("dtw_score")),
    }
    if row.get("dtw_cost", "") != "":
        evidence["dtw_cost"] = _number(row.get("dtw_cost"))
    if row.get("path_length", "") != "":
        evidence["path_length"] = int(_number(row.get("path_length"), 0))
    return evidence


def aggregate_query_matches(match_rows, top_k=5, query_elapsed_seconds=""):
    """Aggregate all segment matches for one query track.

    The input should contain scores for every query segment against every
    reference segment. For each query segment and reference track, the lowest
    segment score is kept. Scores for the same reference track are then
    combined with their median. A reference work keeps the best track among
    its recordings. The returned rows are ranked by the work-level score.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not match_rows:
        return []

    required_fields = [
        "query_segment_id",
        "query_track_id",
        "reference_segment_id",
        "reference_track_id",
        "reference_work_id",
        "dtw_score",
    ]
    missing = [field for field in required_fields if field not in match_rows[0]]
    if missing:
        raise ValueError("Match rows are missing fields: " + ", ".join(missing))

    query_track_ids = {row.get("query_track_id", "") for row in match_rows}
    if len(query_track_ids) != 1:
        raise ValueError("aggregate_query_matches expects one query track")

    # First choose the best reference segment for every query-segment/track
    # pair. This prevents a long reference recording from receiving extra
    # weight just because it has more segments.
    best_by_segment_track = {}
    for row in match_rows:
        key = (row["query_segment_id"], row["reference_track_id"])
        current = best_by_segment_track.get(key)
        if current is None or _match_sort_key(row) < _match_sort_key(current):
            best_by_segment_track[key] = row

    rows_by_track = {}
    for row in best_by_segment_track.values():
        rows_by_track.setdefault(row["reference_track_id"], []).append(row)

    track_results = []
    for reference_track_id, rows in rows_by_track.items():
        scores = [_number(row["dtw_score"]) for row in rows]
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("DTW scores must be finite")

        best_segment = min(rows, key=_match_sort_key)
        evidence = [_evidence_row(row) for row in sorted(rows, key=_segment_sort_key)]
        track_results.append(
            {
                "reference_work_id": rows[0]["reference_work_id"],
                "reference_track_id": reference_track_id,
                "aggregate_dtw_score": median(scores),
                "best_segment_score": _number(best_segment["dtw_score"]),
                "best_query_segment_id": best_segment.get("query_segment_id", ""),
                "best_reference_segment_id": best_segment.get(
                    "reference_segment_id", ""
                ),
                "best_reference_start_seconds": best_segment.get(
                    "reference_start_seconds", ""
                ),
                "matched_segment_count": len(rows),
                "segment_evidence": json.dumps(
                    evidence, ensure_ascii=False, separators=(",", ":")
                ),
                "feature_name": rows[0].get("feature_name", ""),
            }
        )

    # A work can have several recordings. Keep its best recording, using the
    # track ID as a stable tie-breaker.
    best_by_work = {}
    for track_result in track_results:
        work_id = track_result["reference_work_id"]
        current = best_by_work.get(work_id)
        current_key = (
            track_result["aggregate_dtw_score"],
            track_result["reference_track_id"],
        )
        if current is None or current_key < (
            current["aggregate_dtw_score"],
            current["reference_track_id"],
        ):
            best_by_work[work_id] = track_result

    query_row = match_rows[0]
    query_segment_count = len({row["query_segment_id"] for row in match_rows})
    ranked_tracks = sorted(
        best_by_work.values(),
        key=lambda item: (
            item["aggregate_dtw_score"],
            item["reference_work_id"],
        ),
    )

    output_rows = []
    for rank, track_result in enumerate(ranked_tracks[:top_k], start=1):
        output_rows.append(
            {
                "query_track_id": query_row.get("query_track_id", ""),
                "query_work_id": query_row.get("query_work_id", ""),
                "query_split": query_row.get("query_split", ""),
                "query_segment_count": query_segment_count,
                "matched_segment_count": track_result["matched_segment_count"],
                "reference_work_id": track_result["reference_work_id"],
                "reference_track_id": track_result["reference_track_id"],
                "rank": rank,
                "feature_name": track_result["feature_name"],
                "aggregate_dtw_score": track_result["aggregate_dtw_score"],
                "best_segment_score": track_result["best_segment_score"],
                "best_query_segment_id": track_result["best_query_segment_id"],
                "best_reference_segment_id": track_result[
                    "best_reference_segment_id"
                ],
                "best_reference_start_seconds": track_result[
                    "best_reference_start_seconds"
                ],
                "segment_evidence": track_result["segment_evidence"],
                "query_elapsed_seconds": query_elapsed_seconds,
            }
        )
    return output_rows
