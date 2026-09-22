"""Run segment-to-segment ordinary DTW retrieval on cached features."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dtw import ordinary_dtw
from src.features import feature_storage_key


DEFAULT_FEATURE_INDEX = Path(
    "data/features/musicnet_small_v1/musicnet_small_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_small_v1")
DEFAULT_OUTPUT = Path("results/runs/segment_dtw_baseline_v1.csv")
DEFAULT_QUERY_SPLITS = "development,validation,test,ood_test"

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "feature_relpath",
]
OUTPUT_FIELDS = [
    "query_segment_id",
    "query_track_id",
    "query_work_id",
    "query_split",
    "query_start_seconds",
    "reference_segment_id",
    "reference_track_id",
    "reference_work_id",
    "reference_start_seconds",
    "rank",
    "feature_name",
    "dtw_cost",
    "dtw_score",
    "path_length",
    "alignment_path",
    "query_elapsed_seconds",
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
                + feature_name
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


def make_result_row(query_row, reference_row, rank, feature_name, result, elapsed):
    """Create one output row for a ranked match."""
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
        "rank": rank,
        "feature_name": feature_name,
        "dtw_cost": "{:.6f}".format(result["dtw_cost"]),
        "dtw_score": "{:.6f}".format(result["dtw_score"]),
        "path_length": result["path_length"],
        "alignment_path": json.dumps(
            result.get("alignment_path", []), separators=(",", ":")
        ),
        "query_elapsed_seconds": "{:.6f}".format(elapsed),
    }


def retrieve(rows, feature_root, feature_name, query_splits, top_k,
             max_query_segments=None, max_reference_segments=None):
    """Return top-k reference matches for each selected query segment."""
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
    for query_index, query_row in enumerate(query_rows, start=1):
        query_features = load_feature(query_row, feature_root, feature_name)
        started = time.perf_counter()
        matches = []
        for reference_row in reference_rows:
            result = ordinary_dtw(
                query_features,
                reference_features[reference_row["segment_id"]],
            )
            matches.append((result["dtw_score"], reference_row, result))
        elapsed = time.perf_counter() - started
        matches.sort(key=lambda item: item[0])
        for rank, (_, reference_row, result) in enumerate(matches[:top_k], start=1):
            # Score all candidates without storing paths. Recompute only the
            # displayed Top-K matches with their paths for traceable output.
            result = ordinary_dtw(
                query_features,
                reference_features[reference_row["segment_id"]],
                return_path=True,
            )
            output_rows.append(
                make_result_row(
                    query_row,
                    reference_row,
                    rank,
                    feature_name,
                    result,
                    elapsed,
                )
            )
        print("Processed query segments:", query_index, "/", len(query_rows))
    return output_rows


def write_csv(path, rows):
    """Write UTF-8 CSV results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run ordinary DTW retrieval for cached audio segments."
    )
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature", choices=["chroma", "cqt"], default="chroma")
    parser.add_argument("--query-splits", default=DEFAULT_QUERY_SPLITS)
    parser.add_argument("--top-k", type=int, default=5)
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

    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    output_rows = retrieve(
        rows,
        args.feature_root,
        args.feature,
        parse_splits(args.query_splits),
        args.top_k,
        args.max_query_segments,
        args.max_reference_segments,
    )
    write_csv(args.output, output_rows)
    print("Result rows:", len(output_rows))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
