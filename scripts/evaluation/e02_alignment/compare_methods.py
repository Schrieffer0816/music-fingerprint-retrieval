"""Compare ordinary DTW with a frame-wise cosine-distance baseline.

E2 fixes the CQT-derived Chroma representation at hop length 512. The
frame-wise baseline compares frame ``i`` in a query segment directly with
frame ``i`` in a reference segment and averages the cosine distances. It does
not warp time. Work-level aggregation is kept the same as the DTW baseline.
"""

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
from numba import get_num_threads, set_num_threads


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.retrieval.run_work_level_retrieval_from_features import (
    group_by_query_track,
    load_feature,
    make_match_row,
    read_csv,
    write_csv,
)
from src.aggregation import aggregate_query_matches
from src.dtw import (
    batched_mean_frame_cosine_distance,
    batched_ordinary_dtw,
)


DEFAULT_ROOT = Path("data/features/musicnet_e14_medium_cqt_hop512_v1")
DEFAULT_OUTPUT = Path("results/runs/e2_alignment_comparison_v1")
METHODS = {"dtw", "mean_cosine"}


def find_index(root):
    paths = list(root.glob("*features_v1.csv"))
    if len(paths) != 1:
        raise ValueError("Expected one feature index in " + str(root))
    return paths[0]


def load_and_validate_index(root):
    rows = read_csv(find_index(root))
    if not rows:
        raise ValueError("Feature index is empty")
    required = {
        "segment_id", "track_id", "work_id", "split", "dataset_role",
        "feature_relpath", "representation", "hop_length", "chroma_bins",
        "chroma_frames",
    }
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError("Feature index is missing: " + ", ".join(missing))
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Feature index contains duplicate segment IDs")
    for row in rows:
        if row["representation"] != "cqt":
            raise ValueError("E2 requires CQT-derived Chroma features")
        if row["hop_length"] != "512":
            raise ValueError("E2 requires hop_length=512")
        if row["chroma_bins"] != "12" or row["chroma_frames"] != "431":
            raise ValueError("E2 requires Chroma dimensions 12 x 431")
    return rows


def feature_storage_bytes(root):
    return sum(path.stat().st_size for path in (root / "segments").glob("*.npz"))


def load_reference_batches(root, feature_rows, batch_size):
    batches = []
    for start in range(0, len(feature_rows), batch_size):
        batch_rows = feature_rows[start:start + batch_size]
        features = np.stack([
            load_feature(row, root, "chroma") for row in batch_rows
        ])
        batches.append((batch_rows, features))
    return batches


def match_track(method, query_rows, batches, reference_track_count, feature_root):
    """Match one query track and aggregate with the shared rule."""
    evidence = []
    started = time.perf_counter()
    feature_name = "chroma" if method == "dtw" else "chroma_mean_cosine"
    for query in query_rows:
        query_feature = load_feature(query, feature_root, "chroma")
        best = {}
        for reference_rows, reference_features in batches:
            if method == "dtw":
                results = batched_ordinary_dtw(
                    query_feature, reference_features, backend="numba"
                )
            else:
                results = batched_mean_frame_cosine_distance(
                    query_feature, reference_features, backend="numba"
                )
            for reference, result in zip(reference_rows, results):
                key = reference["track_id"]
                candidate = (result["dtw_score"], reference["segment_id"])
                if key not in best or candidate < best[key][0]:
                    best[key] = (candidate, make_match_row(
                        query, reference, result, feature_name
                    ))
        evidence.extend(item[1] for item in best.values())
    ranked = aggregate_query_matches(evidence, top_k=reference_track_count)
    elapsed = time.perf_counter() - started
    for row in ranked:
        row["query_elapsed_seconds"] = f"{elapsed:.6f}"
    return ranked, elapsed


def save_table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_methods(value):
    methods = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise ValueError("Unknown method: " + ", ".join(unknown))
    if not methods:
        raise ValueError("methods must contain at least one method")
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--methods", default="mean_cosine")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-query-tracks", type=int)
    parser.add_argument("--max-segments-per-query", type=int)
    args = parser.parse_args()
    for value in (args.threads, args.batch_size, args.max_query_tracks,
                  args.max_segments_per_query):
        if value is not None and value <= 0:
            raise ValueError("Limits, threads and batch size must be positive")
    methods = parse_methods(args.methods)
    if not args.feature_root.is_dir():
        raise FileNotFoundError(str(args.feature_root))
    rows = load_and_validate_index(args.feature_root)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Use a new or empty output directory to avoid mixing runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_num_threads(args.threads)

    reference_rows = [row for row in rows
                      if row["dataset_role"] == "reference_library"]
    query_rows = [row for row in rows
                  if row["dataset_role"] == "evaluation_query"]
    groups = list(group_by_query_track(query_rows).values())
    if args.max_query_tracks:
        groups = groups[:args.max_query_tracks]
    reference_tracks = {row["track_id"] for row in reference_rows}
    reference_works = {row["work_id"] for row in reference_rows}
    if len(reference_tracks) != 80 or len(reference_works) != 80 or not groups:
        raise ValueError("Expected 80 reference works and nonempty queries")
    if any(row["work_id"] not in reference_works
           or row["track_id"] in reference_tracks
           for group in groups for row in group):
        raise ValueError("Invalid same-work query or reference/query overlap")

    summaries = []
    details = []
    for method in methods:
        method_groups = [group[:] for group in groups]
        if args.max_segments_per_query:
            method_groups = [group[:args.max_segments_per_query]
                             for group in method_groups]
        load_start = time.perf_counter()
        batches = load_reference_batches(
            args.feature_root, reference_rows, args.batch_size
        )
        reference_load_seconds = time.perf_counter() - load_start
        warm = load_feature(method_groups[0][0], args.feature_root, "chroma")
        if method == "dtw":
            batched_ordinary_dtw(warm, batches[0][1], backend="numba")
        else:
            batched_mean_frame_cosine_distance(
                warm, batches[0][1], backend="numba"
            )
        print(method, "reference segments:", len(reference_rows),
              "threads:", get_num_threads(), flush=True)
        method_dir = args.output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        method_details = []
        for index, group in enumerate(method_groups, 1):
            ranked, elapsed = match_track(
                method, group, batches, len(reference_tracks), args.feature_root
            )
            correct = next(row["rank"] for row in ranked
                           if row["reference_work_id"] == group[0]["work_id"])
            write_csv(method_dir / (group[0]["track_id"] + ".csv"), ranked)
            row = dict(
                method=method, feature_type="cqt_chroma", hop_length=512,
                query_track_id=group[0]["track_id"],
                query_work_id=group[0]["work_id"],
                query_segments=len(group), correct_rank=correct,
                top1_work_id=ranked[0]["reference_work_id"],
                query_seconds=round(elapsed, 6),
            )
            details.append(row)
            method_details.append(row)
            save_table(args.output_dir / "queries.csv", details)
            print(method, index, "/", len(method_groups), group[0]["track_id"],
                  "rank:", correct, "seconds:", round(elapsed, 2), flush=True)
        summaries.append(dict(
            method=method, feature_type="cqt_chroma", hop_length=512,
            query_count=len(method_details),
            reference_tracks=len(reference_tracks),
            reference_segments=len(reference_rows),
            reference_load_seconds=round(reference_load_seconds, 6),
            feature_storage_bytes=feature_storage_bytes(args.feature_root),
            threads=get_num_threads(), batch_size=args.batch_size,
            limited_run=bool(args.max_query_tracks or args.max_segments_per_query),
            top1=sum(row["correct_rank"] == 1 for row in method_details)
            / len(method_details),
            recall_at_5=sum(row["correct_rank"] <= 5 for row in method_details)
            / len(method_details),
            recall_at_10=sum(row["correct_rank"] <= 10 for row in method_details)
            / len(method_details),
            mrr=sum(1 / row["correct_rank"] for row in method_details)
            / len(method_details),
            mean_query_seconds=sum(row["query_seconds"] for row in method_details)
            / len(method_details),
        ))
        save_table(args.output_dir / "summary.csv", summaries)
        del batches
        gc.collect()
    print("Completed:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
