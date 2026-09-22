"""Measure coarse-screening recall and the resulting DTW retrieval cost.

E4 uses the medium MusicNet comparison set with CQT-derived Chroma at
hop_length 512. Chroma mean/std summaries rank reference works first; ordinary
DTW is then run only on the selected works. The existing full-library result
from E3 is reused as the no-screening baseline, so E4 does not repeat that
expensive calculation.
"""

import argparse
import csv
import gc
import shutil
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
from src.coarse_screening import rank_query_work_candidates, summarize_chroma
from src.dtw import batched_ordinary_dtw


DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_e14_medium_cqt_hop512_v1")
DEFAULT_BASELINE_DIR = Path(
    "results/runs/e3_feature_resolution_v1/cqt_chroma_h512"
)
DEFAULT_OUTPUT_DIR = Path("results/runs/e4_coarse_screening_v1")
SCREENING_KS = (10, 20, 50, 100)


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
        "segment_id", "track_id", "work_id", "dataset_role", "feature_relpath",
        "representation", "hop_length", "chroma_bins", "chroma_frames",
    }
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError("Feature index is missing: " + ", ".join(missing))
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Feature index contains duplicate segment IDs")
    for row in rows:
        if row["representation"] != "cqt":
            raise ValueError("E4 requires CQT-derived Chroma features")
        if row["hop_length"] != "512":
            raise ValueError("E4 requires hop_length=512")
        if row["chroma_bins"] != "12" or row["chroma_frames"] != "431":
            raise ValueError("E4 requires Chroma dimensions 12 x 431")
    return rows


def feature_storage_bytes(root):
    return sum(path.stat().st_size for path in (root / "segments").glob("*.npz"))


def load_chroma_cache(rows, root):
    """Load Chroma matrices and 24-value summaries once."""
    features = {}
    summaries = {}
    started = time.perf_counter()
    for row in rows:
        matrix = load_feature(row, root, "chroma")
        features[row["segment_id"]] = matrix
        summaries[row["segment_id"]] = summarize_chroma(matrix)
    return features, summaries, time.perf_counter() - started


def build_batches(reference_rows, features, selected_work_ids, batch_size):
    selected_rows = [
        row for row in reference_rows if row["work_id"] in selected_work_ids
    ]
    batches = []
    for start in range(0, len(selected_rows), batch_size):
        batch_rows = selected_rows[start:start + batch_size]
        batch_features = np.stack([
            features[row["segment_id"]] for row in batch_rows
        ])
        batches.append((batch_rows, batch_features))
    return selected_rows, batches


def retrieve_query(query_rows, selected_rows, batches, features):
    """Run ordinary DTW for one query track against selected references."""
    evidence = []
    for query in query_rows:
        query_feature = features[query["segment_id"]]
        best = {}
        for reference_rows, reference_features in batches:
            results = batched_ordinary_dtw(
                query_feature, reference_features, backend="numba"
            )
            for reference, result in zip(reference_rows, results):
                key = reference["track_id"]
                candidate = (result["dtw_score"], reference["segment_id"])
                if key not in best or candidate < best[key][0]:
                    best[key] = (candidate, make_match_row(
                        query, reference, result, "chroma"
                    ))
        evidence.extend(item[1] for item in best.values())
    return aggregate_query_matches(
        evidence, top_k=len({row["work_id"] for row in selected_rows})
    )


def save_table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_baseline(baseline_dir, query_groups):
    """Load the completed E3 full-library ranks and timings."""
    if not baseline_dir.is_dir():
        raise FileNotFoundError(str(baseline_dir))
    details_path = baseline_dir.parent / "queries.csv"
    if not details_path.is_file():
        raise FileNotFoundError(str(details_path))
    details = {
        row["query_track_id"]: row
        for row in read_csv(details_path)
        if row.get("config") == "cqt_chroma_h512"
    }
    expected_ids = {group[0]["track_id"] for group in query_groups}
    if not expected_ids.issubset(details):
        raise ValueError("Baseline does not contain all selected query tracks")
    baseline_files = {}
    for query_track_id in expected_ids:
        source = baseline_dir / (query_track_id + ".csv")
        if not source.is_file():
            raise FileNotFoundError(str(source))
        baseline_files[query_track_id] = source
    return details, baseline_files


def classify_failure(candidate_rank, final_rank):
    if candidate_rank > 0 and final_rank == 0:
        return "coarse_miss"
    if final_rank == 1:
        return "correct_top1"
    if final_rank > 1 and final_rank <= 10:
        return "rerank_top10"
    return "rerank_miss"


def make_query_result(
    config,
    query_group,
    ranked,
    candidate_rank,
    candidate_count,
    candidate_seconds,
    dtw_seconds,
    full_dtw_calls,
    selected_dtw_calls,
):
    query_track_id = query_group[0]["track_id"]
    query_work_id = query_group[0]["work_id"]
    correct_rank = next(
        (int(row["rank"]) for row in ranked
         if row["reference_work_id"] == query_work_id),
        0,
    )
    return dict(
        config=config,
        query_track_id=query_track_id,
        query_work_id=query_work_id,
        query_segments=len(query_group),
        candidate_works=candidate_count,
        candidate_rank=candidate_rank,
        candidate_hit=(1 if candidate_rank <= candidate_count else 0),
        final_correct_rank=correct_rank,
        final_top1_work_id=(ranked[0]["reference_work_id"] if ranked else ""),
        failure_type=classify_failure(candidate_rank, correct_rank),
        full_dtw_calls=full_dtw_calls,
        selected_dtw_calls=selected_dtw_calls,
        dtw_reduction_ratio=(
            1.0 - selected_dtw_calls / full_dtw_calls
            if full_dtw_calls else 0.0
        ),
        coarse_seconds=round(candidate_seconds, 6),
        dtw_seconds=round(dtw_seconds, 6),
        total_seconds=round(candidate_seconds + dtw_seconds, 6),
    )


def make_summary(config, query_results, reference_tracks, reference_segments,
                 reference_cache_seconds, storage_bytes, threads, batch_size):
    count = len(query_results)
    full_calls = sum(row["full_dtw_calls"] for row in query_results)
    selected_calls = sum(row["selected_dtw_calls"] for row in query_results)
    candidate_hits = sum(row["candidate_hit"] for row in query_results)
    final_top1 = sum(row["final_correct_rank"] == 1 for row in query_results)
    recall5 = sum(
        0 < row["final_correct_rank"] <= 5 for row in query_results
    )
    recall10 = sum(
        0 < row["final_correct_rank"] <= 10 for row in query_results
    )
    return dict(
        config=config,
        candidate_works=(
            "all" if config == "full" else int(config[1:])
        ),
        query_count=count,
        reference_tracks=reference_tracks,
        reference_segments=reference_segments,
        candidate_recall=candidate_hits / count,
        final_top1=final_top1 / count,
        final_recall_at_5=recall5 / count,
        final_recall_at_10=recall10 / count,
        final_mrr=sum(
            1 / row["final_correct_rank"]
            if row["final_correct_rank"] else 0.0
            for row in query_results
        ) / count,
        total_full_dtw_calls=full_calls,
        total_selected_dtw_calls=selected_calls,
        dtw_reduction_ratio=(
            1.0 - selected_calls / full_calls if full_calls else 0.0
        ),
        mean_candidate_seconds=sum(
            row["coarse_seconds"] for row in query_results
        ) / count,
        mean_dtw_seconds=sum(row["dtw_seconds"] for row in query_results) / count,
        mean_total_seconds=sum(
            row["total_seconds"] for row in query_results
        ) / count,
        reference_cache_seconds=reference_cache_seconds,
        feature_storage_bytes=storage_bytes,
        threads=threads,
        batch_size=batch_size,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-query-tracks", type=int)
    args = parser.parse_args()
    for value in (args.threads, args.batch_size, args.max_query_tracks):
        if value is not None and value <= 0:
            raise ValueError("Limits, threads and batch size must be positive")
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
    query_groups = list(group_by_query_track(query_rows).values())
    if args.max_query_tracks:
        query_groups = query_groups[:args.max_query_tracks]
    reference_tracks = {row["track_id"] for row in reference_rows}
    reference_works = {row["work_id"] for row in reference_rows}
    if len(reference_tracks) != 80 or len(reference_works) != 80:
        raise ValueError("Expected 80 reference works")
    if any(row["work_id"] not in reference_works
           or row["track_id"] in reference_tracks
           for group in query_groups for row in group):
        raise ValueError("Invalid query/reference split")

    features, summaries, cache_seconds = load_chroma_cache(rows, args.feature_root)
    baseline_details, baseline_files = load_baseline(args.baseline_dir, query_groups)
    coarse_rankings = {}
    candidate_rows = []
    for index, group in enumerate(query_groups, 1):
        started = time.perf_counter()
        ranked = rank_query_work_candidates(
            group, reference_rows, summaries, top_k=None
        )
        elapsed = time.perf_counter() - started
        coarse_rankings[group[0]["track_id"]] = (ranked, elapsed)
        for candidate in ranked:
            item = dict(candidate)
            item["coarse_elapsed_seconds"] = round(elapsed, 6)
            candidate_rows.append(item)
        print("Coarse screening:", index, "/", len(query_groups),
              group[0]["track_id"], "seconds:", round(elapsed, 2), flush=True)
    save_table(args.output_dir / "coarse_candidates.csv", candidate_rows)

    summaries_output = []
    all_query_output = []
    failures_output = []
    config_names = ["full", "k10", "k20", "k50", "k100"]
    for config in config_names:
        config_dir = args.output_dir / config
        config_dir.mkdir(parents=True, exist_ok=True)
        config_results = []
        for index, group in enumerate(query_groups, 1):
            query_track_id = group[0]["track_id"]
            ranked_candidates, coarse_seconds = coarse_rankings[query_track_id]
            if config == "full":
                candidate_count = len(reference_works)
            else:
                candidate_count = min(int(config[1:]), len(reference_works))
            selected_candidates = ranked_candidates[:candidate_count]
            selected_work_ids = {
                row["reference_work_id"] for row in selected_candidates
            }
            candidate_rank = next(
                row["candidate_rank"] for row in ranked_candidates
                if row["reference_work_id"] == group[0]["work_id"]
            )
            full_dtw_calls = len(group) * len(reference_rows)
            selected_reference_rows = [
                row for row in reference_rows if row["work_id"] in selected_work_ids
            ]
            selected_dtw_calls = len(group) * len(selected_reference_rows)

            if config in {"full", "k100"}:
                baseline = baseline_details[query_track_id]
                source = baseline_files[query_track_id]
                target = config_dir / (query_track_id + ".csv")
                shutil.copy2(source, target)
                ranked = []
                final_rank = int(baseline["correct_rank"])
                dtw_seconds = float(baseline["query_seconds"])
                # The copied baseline contains the complete ranking. It is not
                # reloaded here because only aggregate values are needed.
                dtw_seconds = dtw_seconds
            else:
                selected_rows, batches = build_batches(
                    reference_rows, features, selected_work_ids, args.batch_size
                )
                dtw_started = time.perf_counter()
                ranked = retrieve_query(group, selected_rows, batches, features)
                dtw_seconds = time.perf_counter() - dtw_started
                write_csv(config_dir / (query_track_id + ".csv"), ranked)
                final_rank = next(
                    (int(row["rank"]) for row in ranked
                     if row["reference_work_id"] == group[0]["work_id"]),
                    0,
                )
                del batches

            result = make_query_result(
                config, group, ranked, candidate_rank, candidate_count,
                coarse_seconds if config != "full" else 0.0,
                dtw_seconds, full_dtw_calls, selected_dtw_calls,
            )
            if config in {"full", "k100"}:
                result["final_correct_rank"] = final_rank
                result["final_top1_work_id"] = baseline_details[
                    query_track_id
                ]["top1_work_id"]
                result["failure_type"] = classify_failure(
                    candidate_rank, final_rank
                )
            config_results.append(result)
            all_query_output.append(result)
            if result["failure_type"] != "correct_top1":
                failures_output.append(result)
            print(config, index, "/", len(query_groups), query_track_id,
                  "candidate_rank:", candidate_rank,
                  "final_rank:", result["final_correct_rank"],
                  "seconds:", round(result["total_seconds"], 2), flush=True)
        summaries_output.append(make_summary(
            config, config_results, len(reference_tracks), len(reference_rows),
            cache_seconds, feature_storage_bytes(args.feature_root),
            get_num_threads(), args.batch_size,
        ))
        save_table(args.output_dir / "queries.csv", all_query_output)
        save_table(args.output_dir / "failure_cases.csv", failures_output)
        save_table(args.output_dir / "summary.csv", summaries_output)
        gc.collect()

    print("Completed:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
