"""Run the work-level audio query pipeline for a directory of audio files."""

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.retrieval.run_work_level_retrieval_from_audio import (
    AUDIO_OUTPUT_FIELDS,
    DEFAULT_COARSE_TOP_K,
    DEFAULT_FEATURE_INDEX,
    DEFAULT_FEATURE_ROOT,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SEGMENT_SECONDS,
    format_output_rows,
    read_csv,
    retrieve_audio_query,
    check_index_rows,
)


DEFAULT_OUTPUT = Path("results/runs/batch_audio_query_results_v1.csv")
DEFAULT_RUN_LOG_OUTPUT = Path("results/runs/batch_audio_query_run_log_v1.csv")
DEFAULT_QUERY_PATTERN = "*.wav"
PIPELINE_VERSION = "r08_v1"

BATCH_RESULT_FIELDS = [
    "run_id",
    "pipeline_version",
    "query_audio_path",
] + AUDIO_OUTPUT_FIELDS

RUN_LOG_FIELDS = [
    "run_id",
    "pipeline_version",
    "query_audio_path",
    "status",
    "result_row_count",
    "query_segment_count",
    "top1_reference_work_id",
    "top1_reference_track_id",
    "top1_aggregate_dtw_score",
    "query_elapsed_seconds",
    "feature",
    "sample_rate",
    "segment_seconds",
    "top_k",
    "coarse_top_k",
    "max_query_segments",
    "max_reference_segments",
    "feature_index",
    "feature_root",
    "git_revision",
    "error_message",
]


def find_query_audio(query_dir, pattern, recursive=False):
    """Return deterministic audio paths from a query directory."""
    if recursive:
        paths = query_dir.rglob(pattern)
    else:
        paths = query_dir.glob(pattern)
    return sorted(
        path for path in paths if path.is_file()
    )


def get_git_revision():
    """Return the current short Git revision when available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def make_run_id():
    """Create a readable identifier for one batch run."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parameter_text(value):
    """Keep optional command-line values explicit in the run log."""
    return "" if value is None else str(value)


def make_log_row(
    run_id,
    query_path,
    status,
    args,
    git_revision,
    result_rows=None,
    error_message="",
):
    """Create one run-log row for one query audio file."""
    result_rows = result_rows or []
    first = result_rows[0] if result_rows else {}
    return {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "query_audio_path": query_path,
        "status": status,
        "result_row_count": len(result_rows),
        "query_segment_count": first.get("query_segment_count", ""),
        "top1_reference_work_id": first.get("reference_work_id", ""),
        "top1_reference_track_id": first.get("reference_track_id", ""),
        "top1_aggregate_dtw_score": first.get("aggregate_dtw_score", ""),
        "query_elapsed_seconds": first.get("query_elapsed_seconds", ""),
        "feature": args.feature,
        "sample_rate": args.sample_rate,
        "segment_seconds": args.segment_seconds,
        "top_k": args.top_k,
        "coarse_top_k": args.coarse_top_k,
        "max_query_segments": parameter_text(args.max_query_segments),
        "max_reference_segments": parameter_text(args.max_reference_segments),
        "feature_index": str(args.feature_index),
        "feature_root": str(args.feature_root),
        "git_revision": git_revision,
        "error_message": error_message,
    }


def make_result_rows(run_id, query_path, rows):
    """Add batch-level trace fields to R07 result rows."""
    formatted_rows = format_output_rows(rows)
    relative_path = str(query_path).replace("\\", "/")
    for row in formatted_rows:
        row["run_id"] = run_id
        row["pipeline_version"] = PIPELINE_VERSION
        row["query_audio_path"] = relative_path
    return formatted_rows


def write_csv(path, fields, rows):
    """Write a UTF-8 CSV file and create its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_log_rows(rows):
    """Format numeric run-log fields for stable output."""
    formatted = []
    for row in rows:
        item = dict(row)
        for field in ("top1_aggregate_dtw_score", "query_elapsed_seconds"):
            if item.get(field, "") != "":
                item[field] = "{:.6f}".format(float(item[field]))
        formatted.append(item)
    return formatted


def run_batch(args):
    """Run R07 for every query audio and return results and run logs."""
    query_paths = find_query_audio(
        args.query_dir,
        args.query_pattern,
        recursive=args.recursive,
    )
    if not query_paths:
        raise ValueError(
            "No query audio files match "
            + args.query_pattern
            + " in "
            + str(args.query_dir)
        )

    rows = read_csv(args.feature_index)
    check_index_rows(rows)
    run_id = make_run_id()
    git_revision = get_git_revision()
    result_rows = []
    log_rows = []
    for index, audio_path in enumerate(query_paths, start=1):
        relative_path = audio_path.relative_to(args.query_dir).as_posix()
        try:
            query_results = retrieve_audio_query(
                audio_path,
                rows,
                args.feature_root,
                args.feature,
                args.sample_rate,
                args.segment_seconds,
                args.top_k,
                args.max_query_segments,
                args.max_reference_segments,
                args.coarse_top_k,
            )
            result_rows.extend(
                make_result_rows(run_id, relative_path, query_results)
            )
            log_rows.append(
                make_log_row(
                    run_id,
                    relative_path,
                    "success",
                    args,
                    git_revision,
                    query_results,
                )
            )
            print(
                "Processed query audio:",
                index,
                "/",
                len(query_paths),
                relative_path,
            )
        except Exception as error:
            message = type(error).__name__ + ": " + str(error)
            log_rows.append(
                make_log_row(
                    run_id,
                    relative_path,
                    "error",
                    args,
                    git_revision,
                    error_message=message,
                )
            )
            print("Query failed:", relative_path, "-", message)

    return run_id, result_rows, log_rows


def main():
    parser = argparse.ArgumentParser(
        description="Run work-level retrieval for a directory of audio files."
    )
    parser.add_argument("--query-dir", type=Path, required=True)
    parser.add_argument("--query-pattern", default=DEFAULT_QUERY_PATTERN)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_FEATURE_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run-log-output",
        type=Path,
        default=DEFAULT_RUN_LOG_OUTPUT,
    )
    parser.add_argument("--feature", choices=["chroma", "cqt"], default="chroma")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--coarse-top-k", type=int, default=DEFAULT_COARSE_TOP_K)
    parser.add_argument("--max-query-segments", type=int, default=None)
    parser.add_argument("--max-reference-segments", type=int, default=None)
    args = parser.parse_args()

    if not args.query_dir.is_dir():
        raise FileNotFoundError(str(args.query_dir))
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

    run_id, result_rows, log_rows = run_batch(args)
    write_csv(args.output, BATCH_RESULT_FIELDS, result_rows)
    write_csv(args.run_log_output, RUN_LOG_FIELDS, format_log_rows(log_rows))
    print("Batch run ID:", run_id)
    print("Result rows:", len(result_rows))
    print("Successful queries:", sum(row["status"] == "success" for row in log_rows))
    print("Failed queries:", sum(row["status"] == "error" for row in log_rows))
    print("Results output:", args.output)
    print("Run log output:", args.run_log_output)


if __name__ == "__main__":
    main()
