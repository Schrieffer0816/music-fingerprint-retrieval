"""Query the reference library with one audio file."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aggregation import OUTPUT_FIELDS, aggregate_query_matches
from src.audio_io import load_mono_audio, split_full_segments
from src.dtw import ordinary_dtw
from src.features import extract_cqt_and_chroma


DEFAULT_FEATURE_INDEX = Path(
    "data/features/musicnet_small_v1/musicnet_small_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_small_v1")
DEFAULT_OUTPUT = Path("results/runs/audio_query_work_dtw_v1.csv")
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_SEGMENT_SECONDS = 10.0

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
    """Load one cached CQT or Chroma matrix."""
    feature_path = feature_root / Path(row["feature_relpath"])
    if not feature_path.is_file():
        raise FileNotFoundError(str(feature_path))

    with np.load(feature_path, allow_pickle=False) as data:
        if feature_name not in data:
            raise ValueError(
                "Feature file does not contain "
                + feature_name
                + ": "
                + str(feature_path)
            )
        matrix = np.asarray(data[feature_name], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Invalid feature matrix: " + str(feature_path))
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values: " + str(feature_path))
    return matrix


def build_query_rows(query_id, segment_count, sample_rate, segment_seconds):
    """Build metadata rows for the in-memory query segments."""
    rows = []
    for index in range(segment_count):
        start_seconds = index * segment_seconds
        rows.append(
            {
                "segment_id": query_id + "_seg_" + f"{index:04d}",
                "track_id": query_id,
                "work_id": "",
                "split": "audio_query",
                "start_seconds": round(start_seconds, 3),
                "sample_rate": sample_rate,
                "segment_seconds": segment_seconds,
            }
        )
    return rows


def make_match_row(query_row, reference_row, result, feature_name):
    """Create one match row for the R03 aggregation."""
    return {
        "query_segment_id": query_row["segment_id"],
        "query_track_id": query_row["track_id"],
        "query_work_id": query_row["work_id"],
        "query_split": query_row["split"],
        "query_start_seconds": query_row["start_seconds"],
        "reference_segment_id": reference_row["segment_id"],
        "reference_track_id": reference_row["track_id"],
        "reference_work_id": reference_row["work_id"],
        "reference_start_seconds": reference_row.get("start_seconds", ""),
        "feature_name": feature_name,
        "dtw_cost": result["dtw_cost"],
        "dtw_score": result["dtw_score"],
        "path_length": result["path_length"],
    }


def choose_feature(cqt, chroma, feature_name):
    """Choose the feature matrix requested by the user."""
    if feature_name == "cqt":
        return cqt
    return chroma


def retrieve_audio_query(
    query_audio,
    rows,
    feature_root,
    feature_name,
    sample_rate=DEFAULT_SAMPLE_RATE,
    segment_seconds=DEFAULT_SEGMENT_SECONDS,
    top_k=5,
    max_query_segments=None,
    max_reference_segments=None,
):
    """Return work-level results for one audio file."""
    samples, actual_sample_rate = load_mono_audio(query_audio, sample_rate)
    segments = split_full_segments(samples, actual_sample_rate, segment_seconds)
    if not segments:
        raise ValueError("The query audio is shorter than one complete segment")
    if max_query_segments is not None:
        segments = segments[:max_query_segments]

    reference_rows = [row for row in rows if row["split"] == "reference"]
    if max_reference_segments is not None:
        reference_rows = reference_rows[:max_reference_segments]
    if not reference_rows:
        raise ValueError("No reference rows were selected")

    query_id = Path(query_audio).stem
    query_rows = build_query_rows(
        query_id,
        len(segments),
        actual_sample_rate,
        segment_seconds,
    )
    reference_features = {
        row["segment_id"]: load_feature(row, feature_root, feature_name)
        for row in reference_rows
    }

    all_match_rows = []
    started = time.perf_counter()
    for query_row, samples_segment in zip(query_rows, segments):
        cqt, chroma = extract_cqt_and_chroma(samples_segment, actual_sample_rate)
        query_features = choose_feature(cqt, chroma, feature_name)
        for reference_row in reference_rows:
            result = ordinary_dtw(
                query_features,
                reference_features[reference_row["segment_id"]],
            )
            all_match_rows.append(
                make_match_row(query_row, reference_row, result, feature_name)
            )
    elapsed = time.perf_counter() - started
    return aggregate_query_matches(
        all_match_rows,
        top_k=top_k,
        query_elapsed_seconds="{:.6f}".format(elapsed),
    )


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
        description="Query the cached reference library with one audio file."
    )
    parser.add_argument("--query-audio", type=Path, required=True)
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature", choices=["chroma", "cqt"], default="chroma")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    args = parser.parse_args()

    if not args.query_audio.is_file():
        raise FileNotFoundError(str(args.query_audio))
    if not args.feature_index.is_file():
        raise FileNotFoundError(str(args.feature_index))
    if not args.feature_root.is_dir():
        raise FileNotFoundError(str(args.feature_root))
    if args.sample_rate <= 0:
        raise ValueError("sample-rate must be positive")
    if args.segment_seconds <= 0:
        raise ValueError("segment-seconds must be positive")
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")
    if args.max_query_segments is not None and args.max_query_segments <= 0:
        raise ValueError("max-query-segments must be positive")
    if args.max_reference_segments is not None and args.max_reference_segments <= 0:
        raise ValueError("max-reference-segments must be positive")

    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    output_rows = retrieve_audio_query(
        args.query_audio,
        rows,
        args.feature_root,
        args.feature,
        args.sample_rate,
        args.segment_seconds,
        args.top_k,
        args.max_query_segments,
        args.max_reference_segments,
    )
    write_csv(args.output, output_rows)
    print("Query audio:", args.query_audio)
    print("Result rows:", len(output_rows))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
