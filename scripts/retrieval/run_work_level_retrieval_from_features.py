"""Run ordinary DTW retrieval and aggregate results to the work level."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aggregation import OUTPUT_FIELDS, aggregate_query_matches
from src.dtw import batched_ordinary_dtw
from src.features import feature_storage_key


DEFAULT_FEATURE_INDEX = Path(
    "data/features/musicnet_small_v1/musicnet_small_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_small_v1")
DEFAULT_OUTPUT = Path("results/runs/work_dtw_baseline_v1.csv")
DEFAULT_QUERY_SPLITS = "development,validation,test,ood_test"
DEFAULT_REFERENCE_BATCH_SIZE = 64

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "feature_relpath",
]


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_index_rows(rows):
    """Check the fields needed by the retrieval script."""
    if not rows:
        raise ValueError("The feature index is empty")
    missing = [field for field in INDEX_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError("Feature index is missing fields: " + ", ".join(missing))


def load_feature(row, feature_root, feature_name):
    """Load one CQT or Chroma matrix from a segment feature file."""
    stored_feature_name = feature_storage_key(feature_name)
    feature_path = feature_root / Path(row["feature_relpath"])
    if not feature_path.is_file():
        raise FileNotFoundError(str(feature_path))

    with np.load(feature_path, allow_pickle=False) as data:
        if stored_feature_name not in data:
            raise ValueError(
                "Feature file does not contain "
                + stored_feature_name
                + ": "
                + str(feature_path)
            )
        matrix = np.asarray(data[stored_feature_name], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Invalid feature matrix: " + str(feature_path))
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values: " + str(feature_path))
    return matrix


def parse_splits(value):
    """Convert a comma-separated split list into a set."""
    splits = {item.strip() for item in value.split(",") if item.strip()}
    if not splits:
        raise ValueError("query-splits must contain at least one split")
    return splits


def make_match_row(query_row, reference_row, result, feature_name):
    """Create a compact row for aggregation."""
    return {
        "query_segment_id": query_row["segment_id"],
        "query_track_id": query_row["track_id"],
        "query_work_id": query_row["work_id"],
        "query_split": query_row["split"],
        "query_start_seconds": query_row.get("start_seconds", ""),
        "reference_segment_id": reference_row["segment_id"],
        "reference_track_id": reference_row["track_id"],
        "reference_work_id": reference_row["work_id"],
        "reference_start_seconds": reference_row.get("start_seconds", ""),
        "feature_name": feature_name,
        "dtw_cost": result["dtw_cost"],
        "dtw_score": result["dtw_score"],
        "path_length": result["path_length"],
    }


def group_by_query_track(rows):
    """Keep query tracks and their segments in first-seen order."""
    groups = {}
    for row in rows:
        groups.setdefault(row["track_id"], []).append(row)
    return groups


def append_batched_matches(
    all_match_rows,
    query_row,
    query_features,
    reference_rows,
    reference_features,
    feature_name,
    reference_batch_size,
):
    """Append DTW matches in bounded reference batches."""
    for start in range(0, len(reference_rows), reference_batch_size):
        batch_rows = reference_rows[start : start + reference_batch_size]
        batch_features = np.stack(
            [reference_features[row["segment_id"]] for row in batch_rows],
            axis=0,
        )
        batch_results = batched_ordinary_dtw(query_features, batch_features)
        for reference_row, result in zip(batch_rows, batch_results):
            all_match_rows.append(
                make_match_row(query_row, reference_row, result, feature_name)
            )


def retrieve_work_level(
    rows,
    feature_root,
    feature_name,
    query_splits,
    top_k,
    max_query_segments=None,
    max_reference_segments=None,
    reference_batch_size=DEFAULT_REFERENCE_BATCH_SIZE,
):
    """Return work-level Top-K results for each selected query track."""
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

    reference_features = {
        row["segment_id"]: load_feature(row, feature_root, feature_name)
        for row in reference_rows
    }
    output_rows = []
    query_groups = group_by_query_track(query_rows)
    for query_index, query_track_rows in enumerate(query_groups.values(), start=1):
        all_match_rows = []
        started = time.perf_counter()
        for query_row in query_track_rows:
            query_features = load_feature(query_row, feature_root, feature_name)
            append_batched_matches(
                all_match_rows,
                query_row,
                query_features,
                reference_rows,
                reference_features,
                feature_name,
                reference_batch_size,
            )
        elapsed = time.perf_counter() - started
        output_rows.extend(
            aggregate_query_matches(
                all_match_rows,
                top_k=top_k,
                query_elapsed_seconds="{:.6f}".format(elapsed),
            )
        )
        print("Processed query tracks:", query_index, "/", len(query_groups))
    return output_rows


def format_output_rows(rows):
    """Format numeric values for stable CSV output."""
    formatted = []
    for row in rows:
        item = dict(row)
        item["aggregate_dtw_score"] = "{:.6f}".format(row["aggregate_dtw_score"])
        item["best_segment_score"] = "{:.6f}".format(row["best_segment_score"])
        formatted.append(item)
    return formatted


def write_csv(path, rows):
    """Write UTF-8 CSV results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(format_output_rows(rows))


def main():
    parser = argparse.ArgumentParser(
        description="Run ordinary DTW retrieval and aggregate results by work."
    )
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature", choices=["chroma", "cqt"], default="chroma")
    parser.add_argument("--query-splits", default=DEFAULT_QUERY_SPLITS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    parser.add_argument(
        "--reference-batch-size",
        type=int,
        default=DEFAULT_REFERENCE_BATCH_SIZE,
        help="Number of reference segments processed by one parallel DTW batch.",
    )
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
    if args.reference_batch_size <= 0:
        raise ValueError("reference-batch-size must be positive")

    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    output_rows = retrieve_work_level(
        rows,
        args.feature_root,
        args.feature,
        parse_splits(args.query_splits),
        args.top_k,
        args.max_query_segments,
        args.max_reference_segments,
        args.reference_batch_size,
    )
    write_csv(args.output, output_rows)
    print("Result rows:", len(output_rows))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
