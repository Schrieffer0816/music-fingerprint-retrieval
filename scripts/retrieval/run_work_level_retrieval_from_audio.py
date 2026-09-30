"""Query the reference library with one audio file."""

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
from src.audio_io import load_mono_audio, split_full_segments
from src.coarse_screening import rank_query_work_candidates, summarize_chroma
from src.dtw import batched_ordinary_dtw
from src.features import extract_cqt_and_chroma, feature_storage_key


DEFAULT_FEATURE_INDEX = Path(
    "data/features/musicnet_small_v1/musicnet_small_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_small_v1")
DEFAULT_OUTPUT = Path("results/runs/audio_query_work_coarse_dtw_v1.csv")
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_SEGMENT_SECONDS = 10.0
DEFAULT_COARSE_TOP_K = 10
DEFAULT_REFERENCE_BATCH_SIZE = 64

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "feature_relpath",
]

AUDIO_OUTPUT_FIELDS = OUTPUT_FIELDS + [
    "coarse_candidate_rank",
    "coarse_score",
    "coarse_top_k",
    "coarse_elapsed_seconds",
    "dtw_reference_segment_count",
    "dtw_elapsed_seconds",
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


def append_batched_matches(
    all_match_rows,
    query_row,
    query_feature,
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
        batch_results = batched_ordinary_dtw(query_feature, batch_features)
        for reference_row, result in zip(batch_rows, batch_results):
            all_match_rows.append(
                make_match_row(query_row, reference_row, result, feature_name)
            )


def select_coarse_reference_rows(reference_rows, coarse_rows, coarse_top_k):
    """Keep all reference segments belonging to the selected works.

    The coarse stage ranks works, so this selection keeps every segment from
    each selected work before the frame-level DTW stage. A value of zero
    disables coarse screening and returns the complete reference set.
    """
    if coarse_top_k == 0:
        return list(reference_rows)
    selected_work_ids = {
        row["reference_work_id"] for row in coarse_rows[:coarse_top_k]
    }
    if not selected_work_ids:
        raise ValueError("Coarse screening returned no candidate works")
    return [
        row for row in reference_rows if row["work_id"] in selected_work_ids
    ]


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
    coarse_top_k=DEFAULT_COARSE_TOP_K,
    reference_batch_size=DEFAULT_REFERENCE_BATCH_SIZE,
    cached_reference_features=None,
    cached_reference_chroma_summaries=None,
):
    """Return work-level results for one audio file.

    Chroma summaries screen the reference works before frame-level DTW. Set
    ``coarse_top_k`` to zero to run the complete DTW baseline instead.
    """
    if coarse_top_k < 0:
        raise ValueError("coarse_top_k must be zero or positive")
    if reference_batch_size <= 0:
        raise ValueError("reference_batch_size must be positive")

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
    reference_features = cached_reference_features
    if reference_features is None:
        reference_features = {
            row["segment_id"]: load_feature(row, feature_root, feature_name)
            for row in reference_rows
        }
    reference_chroma_summaries = cached_reference_chroma_summaries
    if coarse_top_k > 0 and reference_chroma_summaries is None:
        reference_chroma_summaries = {}
        for row in reference_rows:
            reference_feature = reference_features[row["segment_id"]]
            chroma = (
                reference_feature
                if feature_name == "chroma"
                else load_feature(row, feature_root, "chroma")
            )
            reference_chroma_summaries[row["segment_id"]] = summarize_chroma(chroma)

    total_started = time.perf_counter()
    query_features = {}
    query_chroma_summaries = {}
    for query_row, samples_segment in zip(query_rows, segments):
        cqt, chroma = extract_cqt_and_chroma(samples_segment, actual_sample_rate)
        query_features[query_row["segment_id"]] = choose_feature(
            cqt, chroma, feature_name
        )
        if coarse_top_k > 0:
            query_chroma_summaries[query_row["segment_id"]] = summarize_chroma(
                chroma
            )

    coarse_rows = []
    coarse_elapsed = 0.0
    if coarse_top_k > 0:
        summaries = dict(reference_chroma_summaries)
        summaries.update(query_chroma_summaries)
        coarse_started = time.perf_counter()
        coarse_rows = rank_query_work_candidates(
            query_rows,
            reference_rows,
            summaries,
            top_k=None,
        )
        coarse_elapsed = time.perf_counter() - coarse_started

    dtw_reference_rows = select_coarse_reference_rows(
        reference_rows, coarse_rows, coarse_top_k
    )
    all_match_rows = []
    dtw_started = time.perf_counter()
    for query_row in query_rows:
        query_feature = query_features[query_row["segment_id"]]
        append_batched_matches(
            all_match_rows,
            query_row,
            query_feature,
            dtw_reference_rows,
            reference_features,
            feature_name,
            reference_batch_size,
        )
    dtw_elapsed = time.perf_counter() - dtw_started
    total_elapsed = time.perf_counter() - total_started
    output_rows = aggregate_query_matches(
        all_match_rows,
        top_k=top_k,
        query_elapsed_seconds="{:.6f}".format(total_elapsed),
    )
    coarse_by_work = {
        row["reference_work_id"]: row for row in coarse_rows
    }
    for row in output_rows:
        coarse = coarse_by_work.get(row["reference_work_id"])
        row["coarse_candidate_rank"] = (
            coarse["candidate_rank"] if coarse is not None else ""
        )
        row["coarse_score"] = (
            coarse["coarse_score"] if coarse is not None else ""
        )
        row["coarse_top_k"] = coarse_top_k if coarse_top_k > 0 else "0"
        row["coarse_elapsed_seconds"] = "{:.6f}".format(coarse_elapsed)
        row["dtw_reference_segment_count"] = len(dtw_reference_rows)
        row["dtw_elapsed_seconds"] = "{:.6f}".format(dtw_elapsed)
    return output_rows


def format_output_rows(rows):
    """Format numeric values for stable CSV output."""
    formatted = []
    for row in rows:
        item = dict(row)
        for field in (
            "aggregate_dtw_score",
            "best_segment_score",
            "coarse_score",
            "coarse_elapsed_seconds",
            "dtw_elapsed_seconds",
        ):
            if item.get(field, "") != "":
                item[field] = "{:.6f}".format(float(item[field]))
        formatted.append(item)
    return formatted


def write_csv(path, rows):
    """Write UTF-8 CSV results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=AUDIO_OUTPUT_FIELDS)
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
    parser.add_argument(
        "--coarse-top-k",
        type=int,
        default=DEFAULT_COARSE_TOP_K,
        help="Keep this many Chroma-ranked works before DTW; use 0 to disable",
    )
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    parser.add_argument(
        "--reference-batch-size",
        type=int,
        default=DEFAULT_REFERENCE_BATCH_SIZE,
        help="Number of reference segments processed by one parallel DTW batch.",
    )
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
    if args.coarse_top_k < 0:
        raise ValueError("coarse-top-k must be zero or positive")
    if args.max_query_segments is not None and args.max_query_segments <= 0:
        raise ValueError("max-query-segments must be positive")
    if args.max_reference_segments is not None and args.max_reference_segments <= 0:
        raise ValueError("max-reference-segments must be positive")
    if args.reference_batch_size <= 0:
        raise ValueError("reference-batch-size must be positive")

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
        args.coarse_top_k,
        args.reference_batch_size,
    )
    write_csv(args.output, output_rows)
    print("Query audio:", args.query_audio)
    print("Coarse candidate K:", args.coarse_top_k)
    print("Result rows:", len(output_rows))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
