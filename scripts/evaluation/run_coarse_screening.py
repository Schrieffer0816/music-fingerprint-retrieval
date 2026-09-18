"""Run Chroma summary-feature coarse screening before DTW."""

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
DEFAULT_OUTPUT = Path("results/runs/chroma_coarse_candidates_v1.csv")
DEFAULT_METRICS_OUTPUT = Path("results/runs/chroma_coarse_metrics_v1.csv")
DEFAULT_QUERY_SPLITS = "development,validation,test,ood_test"

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "feature_relpath",
]

CANDIDATE_FIELDS = [
    "query_track_id",
    "query_work_id",
    "query_split",
    "reference_work_id",
    "reference_track_id",
    "candidate_rank",
    "coarse_score",
]

BASE_METRIC_FIELDS = [
    "query_track_id",
    "query_work_id",
    "query_split",
    "query_segment_count",
    "recall_applicable",
    "full_dtw_calls",
    "dtw_calls_if_selected",
    "dtw_reduction_ratio",
    "coarse_elapsed_seconds",
]


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_index_rows(rows):
    """Check the fields needed by the screening script."""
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
            raise ValueError("recall-k values must be positive")
        if number not in values:
            values.append(number)
    if not values:
        raise ValueError("recall-k must contain at least one value")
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
            raise ValueError("Feature file does not contain chroma: " + str(feature_path))
        summary = summarize_chroma(data["chroma"])
    cache[segment_id] = summary
    return summary


def group_by_track(rows):
    """Group rows by track while preserving first-seen order."""
    groups = {}
    for row in rows:
        groups.setdefault(row["track_id"], []).append(row)
    return groups


def make_metrics_row(
    query_rows,
    reference_rows,
    ranked_rows,
    top_k,
    recall_ks,
    elapsed_seconds,
):
    """Create one metrics row for one query track."""
    query_track_id = query_rows[0]["track_id"]
    query_work_id = query_rows[0].get("work_id", "")
    query_segment_count = len({row["segment_id"] for row in query_rows})
    reference_work_ids = {row["work_id"] for row in reference_rows}
    selected = ranked_rows[:top_k]
    selected_reference_segment_count = sum(
        row["reference_segment_count"]
        for row in selected
    )
    full_dtw_calls = query_segment_count * len(reference_rows)
    selected_dtw_calls = query_segment_count * selected_reference_segment_count
    recall_applicable = bool(query_work_id and query_work_id in reference_work_ids)
    item = {
        "query_track_id": query_track_id,
        "query_work_id": query_work_id,
        "query_split": query_rows[0].get("split", ""),
        "query_segment_count": query_segment_count,
        "recall_applicable": "1" if recall_applicable else "0",
        "full_dtw_calls": full_dtw_calls,
        "dtw_calls_if_selected": selected_dtw_calls,
        "dtw_reduction_ratio": (
            1.0 - selected_dtw_calls / full_dtw_calls
            if full_dtw_calls
            else 0.0
        ),
        "coarse_elapsed_seconds": elapsed_seconds,
    }
    for recall_k in recall_ks:
        hit = query_work_id in {
            row["reference_work_id"] for row in ranked_rows[:recall_k]
        }
        item["hit_at_{}".format(recall_k)] = (
            "1" if hit else "0"
        ) if recall_applicable else ""
    return item


def format_candidate_rows(rows):
    """Format candidate scores for stable CSV output."""
    formatted = []
    for row in rows:
        item = dict(row)
        item["coarse_score"] = "{:.6f}".format(row["coarse_score"])
        item["best_segment_score"] = "{:.6f}".format(row["best_segment_score"])
        formatted.append(item)
    return formatted


def format_metric_rows(rows):
    """Format metric values for stable CSV output."""
    formatted = []
    for row in rows:
        item = dict(row)
        item["dtw_reduction_ratio"] = "{:.6f}".format(
            row["dtw_reduction_ratio"]
        )
        formatted.append(item)
    return formatted


def write_csv(path, fieldnames, rows):
    """Write UTF-8 CSV output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def run_screening(
    rows,
    feature_root,
    query_splits,
    top_k,
    recall_ks,
    max_query_segments=None,
    max_reference_segments=None,
):
    """Run coarse screening for all selected query tracks."""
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
    candidate_output = []
    metrics_output = []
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
        elapsed = "{:.6f}".format(time.perf_counter() - started)
        for row in ranked[:top_k]:
            candidate_output.append(row)
        metrics_output.append(
            make_metrics_row(
                query_track_rows,
                reference_rows,
                ranked,
                top_k,
                recall_ks,
                elapsed,
            )
        )
        print("Processed query tracks:", query_index, "/", len(query_groups))
    metric_fields = list(BASE_METRIC_FIELDS)
    for recall_k in recall_ks:
        metric_fields.append("hit_at_{}".format(recall_k))
    return (
        format_candidate_rows(candidate_output),
        metrics_output,
        metric_fields,
    )


def print_recall_summary(metrics_rows, recall_ks):
    """Print aggregate in-library Recall@K values."""
    applicable = [row for row in metrics_rows if row["recall_applicable"] == "1"]
    print("In-library recall queries:", len(applicable))
    for recall_k in recall_ks:
        hits = sum(
            row["hit_at_{}".format(recall_k)] == "1" for row in applicable
        )
        recall = hits / len(applicable) if applicable else 0.0
        print(
            "Recall@{}: {}/{} = {:.6f}".format(
                recall_k, hits, len(applicable), recall
            )
        )


def main():
    parser = argparse.ArgumentParser(
        description="Screen reference works with 24-dimensional Chroma summaries."
    )
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_OUTPUT)
    parser.add_argument("--query-splits", default=DEFAULT_QUERY_SPLITS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--recall-k", default="1,3,5")
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    args = parser.parse_args()

    if not args.feature_index.is_file():
        raise FileNotFoundError(str(args.feature_index))
    if not args.feature_root.is_dir():
        raise FileNotFoundError(str(args.feature_root))
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")
    if args.max_query_segments is not None and args.max_query_segments <= 0:
        raise ValueError("max-query-segments must be positive")
    if args.max_reference_segments is not None and args.max_reference_segments <= 0:
        raise ValueError("max-reference-segments must be positive")

    recall_ks = parse_positive_ints(args.recall_k)
    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    candidate_rows, metrics_rows, metric_fields = run_screening(
        rows,
        args.feature_root,
        parse_splits(args.query_splits),
        args.top_k,
        recall_ks,
        args.max_query_segments,
        args.max_reference_segments,
    )
    write_csv(args.output, CANDIDATE_FIELDS, candidate_rows)
    write_csv(args.metrics_output, metric_fields, format_metric_rows(metrics_rows))
    print_recall_summary(metrics_rows, recall_ks)
    print("Candidate rows:", len(candidate_rows))
    print("Candidate output:", args.output)
    print("Metrics output:", args.metrics_output)


if __name__ == "__main__":
    main()
