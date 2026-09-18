"""Evaluate several candidate values for Chroma coarse screening."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coarse_screening import rank_query_work_candidates, summarize_chroma


DEFAULT_FEATURE_INDEX = Path(
    "data/features/musicnet_small_v1/musicnet_small_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_small_v1")
DEFAULT_OUTPUT = Path("results/runs/chroma_coarse_k_evaluation_v1.csv")
DEFAULT_QUERY_SPLITS = "development,validation,test,ood_test"
DEFAULT_CANDIDATE_KS = "1,3,5,10,15"

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "feature_relpath",
]

OUTPUT_FIELDS = [
    "candidate_k",
    "query_tracks",
    "in_library_queries",
    "ood_queries",
    "hit_count",
    "recall_at_k",
    "full_dtw_calls",
    "screened_dtw_calls",
    "dtw_reduction_ratio",
    "coarse_elapsed_seconds",
]


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_index_rows(rows):
    """Check the fields needed by the evaluation script."""
    if not rows:
        raise ValueError("The feature index is empty")
    missing = [field for field in INDEX_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError("Feature index is missing fields: " + ", ".join(missing))


def parse_splits(value):
    """Convert a comma-separated split list into a set."""
    splits = {item.strip() for item in value.split(",") if item.strip()}
    if not splits:
        raise ValueError("query-splits must contain at least one split")
    return splits


def parse_positive_ints(value):
    """Parse comma-separated positive integers in stable order."""
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        number = int(item)
        if number <= 0:
            raise ValueError("candidate-k values must be positive")
        if number not in values:
            values.append(number)
    if not values:
        raise ValueError("candidate-ks must contain at least one value")
    return values


def load_summary(row, feature_root, cache):
    """Load one Chroma matrix and cache its 24-dimensional summary."""
    segment_id = row["segment_id"]
    if segment_id in cache:
        return cache[segment_id]
    feature_path = feature_root / Path(row["feature_relpath"])
    if not feature_path.is_file():
        raise FileNotFoundError(str(feature_path))
    with np.load(feature_path, allow_pickle=False) as data:
        if "chroma" not in data:
            raise ValueError(
                "Feature file does not contain chroma: " + str(feature_path)
            )
        summary = summarize_chroma(data["chroma"])
    cache[segment_id] = summary
    return summary


def group_by_track(rows):
    """Group rows by track while preserving first-seen order."""
    groups = {}
    for row in rows:
        groups.setdefault(row["track_id"], []).append(row)
    return groups


def rank_all_queries(
    rows,
    feature_root,
    query_splits,
    max_query_segments=None,
    max_reference_segments=None,
):
    """Rank every selected query track once and keep all work candidates."""
    reference_rows = [row for row in rows if row["split"] == "reference"]
    query_rows = [row for row in rows if row["split"] in query_splits]
    if max_reference_segments is not None:
        reference_rows = reference_rows[:max_reference_segments]
    if max_query_segments is not None:
        query_rows = query_rows[:max_query_segments]
    if not reference_rows:
        raise ValueError("No reference rows were selected")
    if not query_rows:
        raise ValueError("No query rows were selected")

    cache = {}
    for row in reference_rows:
        load_summary(row, feature_root, cache)
    query_results = []
    query_groups = group_by_track(query_rows)
    for query_index, query_track_rows in enumerate(query_groups.values(), start=1):
        started = time.perf_counter()
        for row in query_track_rows:
            load_summary(row, feature_root, cache)
        ranked = rank_query_work_candidates(
            query_track_rows,
            reference_rows,
            cache,
            top_k=None,
        )
        query_results.append(
            {
                "query_track_id": query_track_rows[0]["track_id"],
                "query_work_id": query_track_rows[0].get("work_id", ""),
                "query_segment_count": len(
                    {row["segment_id"] for row in query_track_rows}
                ),
                "ranked": ranked,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        print("Processed query tracks:", query_index, "/", len(query_groups))
    return reference_rows, query_results


def evaluate_candidate_k(reference_rows, query_results, candidate_k):
    """Summarize Recall and estimated DTW calls for one candidate K."""
    reference_work_ids = {row["work_id"] for row in reference_rows}
    in_library_ids = {
        item["query_track_id"]
        for item in query_results
        if item["query_work_id"] in reference_work_ids
    }
    hits = 0
    full_dtw_calls = 0
    screened_dtw_calls = 0
    for item in query_results:
        ranked = item["ranked"]
        query_count = item["query_segment_count"]
        full_dtw_calls += query_count * len(reference_rows)
        selected = ranked[:candidate_k]
        selected_segments = sum(
            row["reference_segment_count"] for row in selected
        )
        screened_dtw_calls += query_count * selected_segments
        selected_work_ids = {row["reference_work_id"] for row in selected}
        if (
            item["query_track_id"] in in_library_ids
            and item["query_work_id"] in selected_work_ids
        ):
            hits += 1
    applicable_count = len(in_library_ids)
    return {
        "candidate_k": candidate_k,
        "query_tracks": len(query_results),
        "in_library_queries": applicable_count,
        "ood_queries": len(query_results) - applicable_count,
        "hit_count": hits,
        "recall_at_k": hits / applicable_count if applicable_count else 0.0,
        "full_dtw_calls": full_dtw_calls,
        "screened_dtw_calls": screened_dtw_calls,
        "dtw_reduction_ratio": (
            1.0 - screened_dtw_calls / full_dtw_calls
            if full_dtw_calls
            else 0.0
        ),
        "coarse_elapsed_seconds": sum(
            item["elapsed_seconds"] for item in query_results
        ),
    }


def format_rows(rows):
    """Format numeric fields for stable CSV output."""
    formatted = []
    for row in rows:
        item = dict(row)
        item["recall_at_k"] = "{:.6f}".format(row["recall_at_k"])
        item["dtw_reduction_ratio"] = "{:.6f}".format(
            row["dtw_reduction_ratio"]
        )
        item["coarse_elapsed_seconds"] = "{:.6f}".format(
            row["coarse_elapsed_seconds"]
        )
        formatted.append(item)
    return formatted


def write_csv(path, rows):
    """Write the K evaluation table as UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(format_rows(rows))


def main():
    parser = argparse.ArgumentParser(
        description="Compare several K values for Chroma coarse screening."
    )
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-splits", default=DEFAULT_QUERY_SPLITS)
    parser.add_argument("--candidate-ks", default=DEFAULT_CANDIDATE_KS)
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    args = parser.parse_args()

    if not args.feature_index.is_file():
        raise FileNotFoundError(str(args.feature_index))
    if not args.feature_root.is_dir():
        raise FileNotFoundError(str(args.feature_root))
    if args.max_query_segments is not None and args.max_query_segments <= 0:
        raise ValueError("max-query-segments must be positive")
    if args.max_reference_segments is not None and args.max_reference_segments <= 0:
        raise ValueError("max-reference-segments must be positive")

    candidate_ks = parse_positive_ints(args.candidate_ks)
    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    reference_rows, query_results = rank_all_queries(
        rows,
        args.feature_root,
        parse_splits(args.query_splits),
        args.max_query_segments,
        args.max_reference_segments,
    )
    output_rows = [
        evaluate_candidate_k(reference_rows, query_results, candidate_k)
        for candidate_k in candidate_ks
    ]
    write_csv(args.output, output_rows)
    print("K evaluation rows:", len(output_rows))
    for row in output_rows:
        print(
            "K={}: Recall@{}={:.6f}, DTW calls={} -> {}, reduction={:.6f}".format(
                row["candidate_k"],
                row["candidate_k"],
                row["recall_at_k"],
                row["full_dtw_calls"],
                row["screened_dtw_calls"],
                row["dtw_reduction_ratio"],
            )
        )
    print("Output:", args.output)


if __name__ == "__main__":
    main()
