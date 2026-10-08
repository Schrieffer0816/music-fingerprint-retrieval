"""Evaluate the locked Delta Chroma setup on the independent test queries."""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.threshold.compare_validation_delta_hop1024 import (  # noqa: E402
    DELTA_HALF_WINDOW, HOP_LENGTH, SAMPLE_RATE, score_reference,
)
from scripts.evaluation.threshold.rolling_dtw_utils import (  # noqa: E402
    PeakMemory, REFERENCE_INDEX, query_chroma, read_csv, write_csv,
)
from src.chroma_delta import chroma_delta  # noqa: E402


QUERY_MANIFEST = ROOT / "data/manifests/threshold_test_provisional_v1.csv"
DEFAULT_OUTPUT = ROOT / "results/runs/independent_test_delta_hop1024_v1"
THRESHOLD = 0.265
SUMMARY_FIELDS = [
    "query_id", "label", "source_dataset", "instrument", "target_work_id",
    "top1_work_id", "top1_score", "top5_work_ids", "target_rank",
    "top1_correct", "accepted", "correct_and_accepted", "score_seconds",
    "total_seconds", "peak_rss_mb",
]
PAIR_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score", "end_frame"]


def calculate_test_metrics(rows):
    """Report ranking and locked-threshold results without selecting a new threshold."""
    positives = [row for row in rows if row["label"] == "in_library"]
    negatives = [row for row in rows if row["label"] == "out_of_library"]
    if len(positives) != 40 or len(negatives) != 60:
        raise ValueError("Expected 40 positive and 60 negative test queries")

    def group_metrics(group):
        return {
            "count": len(group),
            "top1_correct": sum(int(row["top1_correct"]) for row in group),
            "top5_correct": sum(int(row["target_rank"]) <= 5 for row in group),
            "accepted": sum(int(row["accepted"]) for row in group),
            "correct_and_accepted": sum(int(row["correct_and_accepted"]) for row in group),
        }

    positive_by_instrument = {
        instrument: group_metrics([row for row in positives if row["instrument"] == instrument])
        for instrument in sorted({row["instrument"] for row in positives})
    }
    negative_by_instrument = {}
    for instrument in sorted({row["instrument"] for row in negatives}):
        group = [row for row in negatives if row["instrument"] == instrument]
        negative_by_instrument[instrument] = {
            "count": len(group),
            "false_accepted": sum(int(row["accepted"]) for row in group),
        }
    positive_scores = [float(row["top1_score"]) for row in positives]
    negative_scores = [float(row["top1_score"]) for row in negatives]
    auc = sum(
        1 if positive < negative else 0.5 if positive == negative else 0
        for positive in positive_scores for negative in negative_scores
    ) / (len(positive_scores) * len(negative_scores))
    return {
        "settings": {
            "reference_count": 304, "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH, "delta_half_window_frames": DELTA_HALF_WINDOW,
            "transposition_shifts": 1, "coarse_screening": False,
            "dtw": "Numba rolling subsequence DTW, covered_frames, normalized by query frames",
            "acceptance_rule": "Top-1 distance <= 0.265", "threshold": THRESHOLD,
            "threshold_source": "locked from the validation set before this test",
        },
        "positive": group_metrics(positives),
        "negative": {
            "count": len(negatives),
            "false_accepted": sum(int(row["accepted"]) for row in negatives),
        },
        "positive_by_instrument": positive_by_instrument,
        "negative_by_instrument": negative_by_instrument,
        "roc_auc_top1_distance": auc,
        "mean_total_seconds": sum(float(row["total_seconds"]) for row in rows) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=8)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queries = read_csv(QUERY_MANIFEST)
    if (len(queries) != 100 or len({row["query_id"] for row in queries}) != 100
            or any(row["split"] != "test" for row in queries)):
        raise ValueError("Expected 100 distinct independent test queries")
    if sum(row["label"] == "in_library" for row in queries) != 40:
        raise ValueError("Expected 40 positive test queries")
    if sum(row["label"] == "out_of_library" for row in queries) != 60:
        raise ValueError("Expected 60 negative test queries")

    references = read_csv(REFERENCE_INDEX)
    if len(references) != 304 or len({row["musicnet_id"] for row in references}) != 304:
        raise ValueError("Expected 304 distinct reference recordings")
    if any(int(row["hop_length"]) != HOP_LENGTH or int(row["sample_rate"]) != SAMPLE_RATE
           for row in references):
        raise ValueError("Reference features do not use 22050 Hz and hop 1024")
    reference_ids = {row["musicnet_id"] for row in references}
    reference_work_ids = {row["work_id"] for row in references}
    if any(row["target_work_id"] not in reference_work_ids
           for row in queries if row["label"] == "in_library"):
        raise ValueError("A positive target work is absent from the reference library")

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
            print(f"{number}/100 {query_id} reused", flush=True)
            continue
        started = time.perf_counter()
        query_delta = chroma_delta(query_chroma(query_row), DELTA_HALF_WINDOW)
        score_started = time.perf_counter()
        with PeakMemory() as memory:
            tasks = ((query_id, query_delta, reference) for reference in references)
            if args.workers == 1:
                ranked = list(map(score_reference, tasks))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    ranked = list(pool.map(score_reference, tasks, chunksize=1))
        score_seconds = time.perf_counter() - score_started
        ranked.sort(key=lambda row: (row["score"], row["musicnet_id"]))
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank
        if (len(ranked) != 304
                or {row["musicnet_id"] for row in ranked} != reference_ids):
            raise ValueError("Incomplete reference coverage: " + query_id)
        write_csv(args.output_dir / (query_id + "_pairs.csv"), PAIR_FIELDS, ranked)

        target = query_row["target_work_id"]
        target_result = next((row for row in ranked if target and row["reference_work_id"] == target), None)
        if query_row["label"] == "in_library" and target_result is None:
            raise ValueError("Positive target missing: " + query_id)
        accepted = int(ranked[0]["score"] <= THRESHOLD)
        top1_correct = int(ranked[0]["reference_work_id"] == target) if target_result else 0
        summaries.append({
            "query_id": query_id, "label": query_row["label"],
            "source_dataset": query_row["source_dataset"],
            "instrument": query_row["instrument"], "target_work_id": target,
            "top1_work_id": ranked[0]["reference_work_id"],
            "top1_score": ranked[0]["score"],
            "top5_work_ids": ";".join(row["reference_work_id"] for row in ranked[:5]),
            "target_rank": target_result["rank"] if target_result else "",
            "top1_correct": top1_correct if target_result else "",
            "accepted": accepted,
            "correct_and_accepted": top1_correct * accepted if target_result else "",
            "score_seconds": round(score_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(memory.peak_bytes / (1024 * 1024), 1),
        })
        write_csv(summary_path, SUMMARY_FIELDS, summaries)
        print(f"{number}/100 {query_id} top1={ranked[0]['reference_work_id']} "
              f"rank={target_result['rank'] if target_result else '-'} "
              f"score={ranked[0]['score']:.4f} accepted={accepted} "
              f"time={summaries[-1]['total_seconds']:.1f}s", flush=True)

    if len(summaries) == 100:
        metrics = calculate_test_metrics(summaries)
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
