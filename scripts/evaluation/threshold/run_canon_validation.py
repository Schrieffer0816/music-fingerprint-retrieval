"""Rerun 102 validation queries against the 305-work Canon demo library."""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.threshold.compare_validation_delta_hop1024 import (  # noqa: E402
    DELTA_HALF_WINDOW, HOP_LENGTH, SAMPLE_RATE, calculate_metrics,
    score_reference,
)
from scripts.evaluation.threshold.rolling_dtw_utils import (  # noqa: E402
    PeakMemory, REFERENCE_ROOT, load_reference, query_chroma, read_csv,
    write_csv,
)
from src.chroma_delta import chroma_delta  # noqa: E402
from src.dtw import frame_cosine_distance  # noqa: E402
from src.subsequence_dtw import align_cost_matrix  # noqa: E402


QUERY_MANIFEST = ROOT / "data/manifests/threshold_validation_canon_v2.csv"
REFERENCE_INDEX = REFERENCE_ROOT / "musicnet_canon_demo_full_features_v1.csv"
DEFAULT_OUTPUT = ROOT / "results/runs/threshold_validation_canon_rolling_hop1024_v2"
PRIOR_THRESHOLD = 0.265
SUMMARY_FIELDS = [
    "query_id", "label", "source_dataset", "instrument", "target_work_id",
    "top1_work_id", "top1_score", "top5_work_ids", "target_rank",
    "target_score", "top1_correct", "score_seconds", "total_seconds", "peak_rss_mb",
]
PAIR_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score", "end_frame"]
PATH_FIELDS = [
    "query_id", "rank", "musicnet_id", "reference_work_id", "score",
    "start_seconds", "end_seconds",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=8)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queries = read_csv(QUERY_MANIFEST)
    if (len(queries) != 102 or len({row["query_id"] for row in queries}) != 102
            or any(row["split"] != "validation" for row in queries)
            or sum(row["label"] == "in_library" for row in queries) != 42
            or sum(row["label"] == "out_of_library" for row in queries) != 60):
        raise ValueError("Expected 102 validation queries: 42 positive, 60 negative")
    references = read_csv(REFERENCE_INDEX)
    if (len(references) != 305
            or len({row["musicnet_id"] for row in references}) != 305
            or len({row["work_id"] for row in references}) != 305):
        raise ValueError("Expected 305 distinct reference works")
    if any(int(row["sample_rate"]) != SAMPLE_RATE or int(row["hop_length"]) != HOP_LENGTH
           for row in references):
        raise ValueError("Reference features must use 22050 Hz and hop 1024")
    reference_ids = {row["musicnet_id"] for row in references}
    reference_works = {row["work_id"] for row in references}
    if any(row["target_work_id"] not in reference_works
           for row in queries if row["label"] == "in_library"):
        raise ValueError("A positive target is missing from the 305-work library")
    reference_by_id = {row["musicnet_id"]: row for row in references}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    if summary_path.exists() and not args.resume:
        raise FileExistsError(str(summary_path) + " (use --resume)")
    summaries = read_csv(summary_path) if summary_path.exists() else []
    completed = {row["query_id"] for row in summaries}
    if len(completed) != len(summaries) or not completed <= {row["query_id"] for row in queries}:
        raise ValueError("Existing summary has duplicate or unknown query IDs")

    for number, query_row in enumerate(queries, start=1):
        query_id = query_row["query_id"]
        if query_id in completed:
            pairs = read_csv(args.output_dir / (query_id + "_pairs.csv"))
            if len(pairs) != 305 or {row["musicnet_id"] for row in pairs} != reference_ids:
                raise ValueError("Saved reference coverage is incomplete: " + query_id)
            if not (args.output_dir / (query_id + "_top5_paths.csv")).is_file():
                raise FileNotFoundError("Saved Top-5 paths are missing: " + query_id)
            print(f"{number}/102 {query_id} reused", flush=True)
            continue

        started = time.perf_counter()
        query_delta = chroma_delta(query_chroma(query_row), DELTA_HALF_WINDOW)
        score_started = time.perf_counter()
        with PeakMemory() as memory:
            tasks = ((query_id, query_delta, row) for row in references)
            if args.workers == 1:
                ranked = list(map(score_reference, tasks))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    ranked = list(pool.map(score_reference, tasks, chunksize=1))
        score_seconds = time.perf_counter() - score_started
        ranked.sort(key=lambda row: (row["score"], row["musicnet_id"]))
        if len(ranked) != 305 or {row["musicnet_id"] for row in ranked} != reference_ids:
            raise ValueError("Incomplete reference coverage: " + query_id)
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank
        write_csv(args.output_dir / (query_id + "_pairs.csv"), PAIR_FIELDS, ranked)

        paths = []
        for winner in ranked[:5]:
            reference_delta = chroma_delta(
                load_reference(reference_by_id[winner["musicnet_id"]]), DELTA_HALF_WINDOW
            )
            cost = frame_cosine_distance(query_delta, reference_delta) / 2.0
            alignment = align_cost_matrix(cost, subsequence=True, step_cost="covered_frames")
            if (abs(alignment["score"] - winner["score"]) > 1e-4
                    or int(alignment["path"][-1, 1]) != int(winner["end_frame"])):
                raise ValueError("Rolling score and restored path differ: " + query_id)
            path = alignment["path"]
            paths.append({
                "query_id": query_id, "rank": winner["rank"],
                "musicnet_id": winner["musicnet_id"],
                "reference_work_id": winner["reference_work_id"],
                "score": winner["score"],
                "start_seconds": round(int(path[0, 1]) * HOP_LENGTH / SAMPLE_RATE, 3),
                "end_seconds": round((int(path[-1, 1]) + 1) * HOP_LENGTH / SAMPLE_RATE, 3),
            })
        write_csv(args.output_dir / (query_id + "_top5_paths.csv"), PATH_FIELDS, paths)

        target = query_row["target_work_id"]
        target_result = next(
            (row for row in ranked if target and row["reference_work_id"] == target), None
        )
        if query_row["label"] == "in_library" and target_result is None:
            raise ValueError("Positive target missing: " + query_id)
        summaries.append({
            "query_id": query_id, "label": query_row["label"],
            "source_dataset": query_row["source_dataset"],
            "instrument": query_row["instrument"], "target_work_id": target,
            "top1_work_id": ranked[0]["reference_work_id"],
            "top1_score": ranked[0]["score"],
            "top5_work_ids": ";".join(row["reference_work_id"] for row in ranked[:5]),
            "target_rank": target_result["rank"] if target_result else "",
            "target_score": target_result["score"] if target_result else "",
            "top1_correct": int(ranked[0]["reference_work_id"] == target)
            if target_result else "",
            "score_seconds": round(score_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(memory.peak_bytes / (1024 * 1024), 1),
        })
        write_csv(summary_path, SUMMARY_FIELDS, summaries)
        print(f"{number}/102 {query_id} top1={ranked[0]['reference_work_id']} "
              f"target_rank={target_result['rank'] if target_result else '-'} "
              f"score={ranked[0]['score']:.4f} time={summaries[-1]['total_seconds']:.1f}s",
              flush=True)

    if len(summaries) == 102:
        metrics, roc_points = calculate_metrics(summaries)
        # ROC points are supplied for later threshold selection; no new threshold is locked here.
        for key in list(metrics):
            if key.startswith("youden_"):
                del metrics[key]
        positives = [row for row in summaries if row["label"] == "in_library"]
        negatives = [row for row in summaries if row["label"] == "out_of_library"]
        metrics["prior_304_work_threshold"] = {
            "threshold": PRIOR_THRESHOLD,
            "positive_accepted": sum(float(row["top1_score"]) <= PRIOR_THRESHOLD for row in positives),
            "positive_correct_and_accepted": sum(
                float(row["top1_score"]) <= PRIOR_THRESHOLD and int(row["top1_correct"]) == 1
                for row in positives
            ),
            "negative_false_accepted": sum(
                float(row["top1_score"]) <= PRIOR_THRESHOLD for row in negatives
            ),
            "note": "Diagnostic only; a new 305-work threshold has not been selected",
        }
        metrics["settings"] = {
            "reference_count": 305, "validation_query_count": 102,
            "positive_count": 42, "negative_count": 60,
            "sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH,
            "delta_half_window_frames": DELTA_HALF_WINDOW,
            "transposition_shifts": 1, "coarse_screening": False,
            "dtw": "Numba rolling subsequence DTW, covered_frames, normalized by query frames",
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_csv(args.output_dir / "roc_points.csv",
                  ["threshold", "tpr", "fpr", "youden_j"], roc_points)
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
