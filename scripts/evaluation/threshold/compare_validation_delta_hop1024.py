"""Compare pure Delta Chroma with the completed Chroma validation run.

Only the Delta Chroma scores are recomputed. The matching Chroma results
already cover the same 100 queries, 304 works, hop 1024, and zero-shift DTW.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.threshold.rolling_dtw_utils import (  # noqa: E402
    PeakMemory, REFERENCE_INDEX, load_reference, query_chroma, read_csv,
    write_csv,
)
from src.chroma_delta import chroma_delta  # noqa: E402
from src.dtw import frame_cosine_distance  # noqa: E402
from src.subsequence_dtw import align_cost_matrix, score_chroma_rolling  # noqa: E402


QUERY_MANIFEST = ROOT / "data/manifests/threshold_validation_provisional_v1.csv"
CHROMA_RUN = ROOT / "results/runs/threshold_validation_rolling_hop1024_v1"
DEFAULT_OUTPUT = ROOT / "results/runs/delta_validation_rolling_hop1024_v1"
DELTA_HALF_WINDOW = 5
SAMPLE_RATE = 22050
HOP_LENGTH = 1024
SUMMARY_FIELDS = ["query_id", "label", "source_dataset", "instrument", "target_work_id",
                  "top1_work_id", "top1_score", "top5_work_ids", "target_rank",
                  "target_score", "top1_correct", "score_seconds", "total_seconds", "peak_rss_mb"]
PAIR_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score", "end_frame"]
PATH_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score",
               "start_seconds", "end_seconds"]


def score_reference(task):
    query_id, query_delta, row = task
    reference = chroma_delta(load_reference(row), DELTA_HALF_WINDOW)
    score, end = score_chroma_rolling(query_delta, reference, distance_scale=0.5)
    return {"query_id": query_id, "musicnet_id": row["musicnet_id"],
            "reference_work_id": row["work_id"], "score": score, "end_frame": end}


def calculate_metrics(rows):
    positives = [row for row in rows if row["label"] == "in_library"]
    negatives = [row for row in rows if row["label"] == "out_of_library"]
    p_scores = [float(row["top1_score"]) for row in positives]
    n_scores = [float(row["top1_score"]) for row in negatives]
    auc = sum(1 if p < n else 0.5 if p == n else 0
              for p in p_scores for n in n_scores) / (len(p_scores) * len(n_scores))
    thresholds = sorted(set(p_scores + n_scores))
    points = []
    for threshold in thresholds:
        tpr = sum(score <= threshold for score in p_scores) / len(p_scores)
        fpr = sum(score <= threshold for score in n_scores) / len(n_scores)
        points.append({"threshold": threshold, "tpr": tpr, "fpr": fpr,
                       "youden_j": tpr - fpr})
    best = max(points, key=lambda row: (row["youden_j"], row["tpr"], -row["fpr"]))
    rank_values = [int(row["target_rank"]) for row in positives]
    metrics = {
        "query_count": len(rows), "positive_count": len(positives),
        "negative_count": len(negatives),
        "top1_correct": sum(int(row["top1_correct"]) for row in positives),
        "recall_at_5": sum(int(row["target_rank"]) <= 5 for row in positives) / len(positives),
        "mean_target_rank_positive": sum(rank_values) / len(rank_values),
        "median_target_rank_positive": float(np.median(rank_values)),
        "auc_top1_min_distance": auc,
        "score_threshold_direction": "accept as in-library when top1_score <= threshold",
        "youden_threshold_candidate": best["threshold"],
        "youden_tpr": best["tpr"], "youden_fpr": best["fpr"],
        "youden_specificity": 1.0 - best["fpr"],
        "positive_by_instrument": {},
    }
    for instrument in sorted({row["instrument"] for row in positives}):
        group = [row for row in positives if row["instrument"] == instrument]
        metrics["positive_by_instrument"][instrument] = {
            "count": len(group), "top1_correct": sum(int(row["top1_correct"]) for row in group),
            "recall_at_5": sum(int(row["target_rank"]) <= 5 for row in group) / len(group),
        }
    return metrics, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=8)
    parser.add_argument("--query-ids", nargs="*")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queries = [row for row in read_csv(QUERY_MANIFEST) if row["split"] == "validation"]
    if len(queries) != 100 or len({row["query_id"] for row in queries}) != 100:
        raise ValueError("Expected 100 distinct validation queries")
    if sum(row["label"] == "in_library" for row in queries) != 40:
        raise ValueError("Expected 40 positive validation queries")
    if sum(row["label"] == "out_of_library" for row in queries) != 60:
        raise ValueError("Expected 60 negative validation queries")
    if args.query_ids:
        unknown = set(args.query_ids) - {row["query_id"] for row in queries}
        if unknown:
            raise ValueError("Unknown validation query: " + ", ".join(sorted(unknown)))
        queries = [row for row in queries if row["query_id"] in args.query_ids]

    references = read_csv(REFERENCE_INDEX)
    if len(references) != 304 or len({row["musicnet_id"] for row in references}) != 304:
        raise ValueError("Expected all 304 reference recordings")
    if any(int(row["hop_length"]) != HOP_LENGTH or int(row["sample_rate"]) != SAMPLE_RATE
           for row in references):
        raise ValueError("Reference features do not use 22050 Hz and hop 1024")
    reference_ids = {row["musicnet_id"] for row in references}
    reference_by_id = {row["musicnet_id"]: row for row in references}

    chroma_rows = {row["query_id"]: row for row in read_csv(CHROMA_RUN / "summary.csv")}
    if len(chroma_rows) != 100:
        raise ValueError("The Chroma comparison must contain all 100 validation queries")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    if summary_path.exists() and not args.resume:
        raise FileExistsError(str(summary_path) + " (use --resume)")
    summaries = read_csv(summary_path) if summary_path.exists() else []
    completed = {row["query_id"] for row in summaries}

    for number, query_row in enumerate(queries, start=1):
        query_id = query_row["query_id"]
        if query_id in completed:
            print(f"{number}/{len(queries)} {query_id} reused", flush=True)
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
        write_csv(args.output_dir / (query_id + "_pairs.csv"), PAIR_FIELDS, ranked)

        paths = []
        for winner in ranked[:5]:
            reference = reference_by_id[winner["musicnet_id"]]
            reference_delta = chroma_delta(load_reference(reference), DELTA_HALF_WINDOW)
            cost = frame_cosine_distance(query_delta, reference_delta) / 2.0
            aligned = align_cost_matrix(cost, subsequence=True, step_cost="covered_frames")
            if abs(aligned["score"] - winner["score"]) > 1e-4:
                raise ValueError("Rolling/full score mismatch: " + query_id + " / " + winner["musicnet_id"])
            path = aligned["path"]
            if int(path[-1, 1]) != int(winner["end_frame"]):
                raise ValueError("Rolling/full endpoint mismatch: " + query_id + " / " + winner["musicnet_id"])
            paths.append({"query_id": query_id, "rank": winner["rank"],
                          "musicnet_id": winner["musicnet_id"],
                          "reference_work_id": winner["reference_work_id"],
                          "score": winner["score"],
                          "start_seconds": round(int(path[0, 1]) * HOP_LENGTH / SAMPLE_RATE, 3),
                          "end_seconds": round((int(path[-1, 1]) + 1) * HOP_LENGTH / SAMPLE_RATE, 3)})
        write_csv(args.output_dir / (query_id + "_top5_paths.csv"), PATH_FIELDS, paths)

        target = query_row["target_work_id"]
        target_result = next((row for row in ranked if target and row["reference_work_id"] == target), None)
        if query_row["label"] == "in_library" and target_result is None:
            raise ValueError("Positive target missing from reference library: " + query_id)
        chroma_result = chroma_rows[query_id]
        if any(chroma_result[key] != query_row[key] for key in (
            "label", "source_dataset", "instrument", "target_work_id"
        )):
            raise ValueError("Chroma and Delta query metadata differ: " + query_id)
        summaries.append({
            "query_id": query_id, "label": query_row["label"],
            "source_dataset": query_row["source_dataset"], "instrument": query_row["instrument"],
            "target_work_id": target,
            "top1_work_id": ranked[0]["reference_work_id"],
            "top1_score": ranked[0]["score"],
            "top5_work_ids": ";".join(row["reference_work_id"] for row in ranked[:5]),
            "target_rank": target_result["rank"] if target_result else "",
            "target_score": target_result["score"] if target_result else "",
            "top1_correct": int(ranked[0]["reference_work_id"] == target)
            if query_row["label"] == "in_library" else "",
            "score_seconds": round(score_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(memory.peak_bytes / (1024 * 1024), 1),
        })
        write_csv(summary_path, SUMMARY_FIELDS, summaries)
        print(f"{number}/{len(queries)} {query_id} {query_row['label']} "
              f"top1={ranked[0]['reference_work_id']} target_rank={target_result['rank'] if target_result else ''} "
              f"score={score_seconds:.1f}s total={summaries[-1]['total_seconds']:.1f}s", flush=True)

    if len(queries) == 100:
        delta_summaries = {row["query_id"]: row for row in read_csv(summary_path)}
        if set(delta_summaries) != set(chroma_rows):
            raise ValueError("Delta and Chroma do not cover the same 100 queries")
        chroma_summary = [dict(row) for row in read_csv(CHROMA_RUN / "summary.csv")]
        expected_reference_ids = {row["musicnet_id"] for row in references}
        for method, output_dir in (("Chroma", CHROMA_RUN),
                                   ("Delta Chroma", args.output_dir)):
            for query_id in chroma_rows:
                pairs = read_csv(output_dir / (query_id + "_pairs.csv"))
                if (len(pairs) != 304
                        or {row["musicnet_id"] for row in pairs} != expected_reference_ids):
                    raise ValueError(method + " reference coverage is incomplete: " + query_id)
        delta_summary = list(delta_summaries.values())
        chroma_metrics, chroma_roc = calculate_metrics(chroma_summary)
        delta_metrics, delta_roc = calculate_metrics(delta_summary)
        comparison = []
        for method, metrics in (("chroma_12d", chroma_metrics), ("delta_chroma_12d", delta_metrics)):
            comparison.append({"method": method, **{
                key: value for key, value in metrics.items() if key != "positive_by_instrument"
            }})
        write_csv(args.output_dir / "comparison_metrics.csv", list(comparison[0]), comparison)
        write_csv(args.output_dir / "chroma_roc_points.csv", ["threshold", "tpr", "fpr", "youden_j"], chroma_roc)
        write_csv(args.output_dir / "delta_roc_points.csv", ["threshold", "tpr", "fpr", "youden_j"], delta_roc)
        per_query = []
        for query in read_csv(QUERY_MANIFEST):
            if query["split"] != "validation":
                continue
            chroma = chroma_rows[query["query_id"]]
            delta = delta_summaries[query["query_id"]]
            per_query.append({"query_id": query["query_id"], "label": query["label"],
                              "instrument": query["instrument"], "target_work_id": query["target_work_id"],
                              "chroma_top1_work_id": chroma["top1_work_id"],
                              "chroma_top1_score": chroma["top1_score"],
                              "chroma_target_rank": chroma["target_rank"],
                              "delta_top1_work_id": delta["top1_work_id"],
                              "delta_top1_score": delta["top1_score"],
                              "delta_target_rank": delta["target_rank"],
                              "delta_rank_change": (int(chroma["target_rank"]) - int(delta["target_rank"]))
                              if query["label"] == "in_library" else ""})
        write_csv(args.output_dir / "per_query_comparison.csv", list(per_query[0]), per_query)
        (args.output_dir / "metrics.json").write_text(json.dumps({
            "settings": {"sample_rate": SAMPLE_RATE, "hop_length": HOP_LENGTH,
                         "delta_half_window_frames": DELTA_HALF_WINDOW,
                         "transposition_shifts": 1, "reference_count": 304,
                         "validation_query_count": 100, "positive_count": 40, "negative_count": 60,
                         "dtw": "Numba rolling subsequence DTW, covered_frames, normalized by query frames"},
            "chroma": chroma_metrics, "delta_chroma": delta_metrics,
            "threshold_note": "Youden thresholds are validation-set candidates; lock before independent test."},
            indent=2) + "\n", encoding="utf-8")
        print("Chroma:", json.dumps(chroma_metrics, ensure_ascii=False), flush=True)
        print("Delta:", json.dumps(delta_metrics, ensure_ascii=False), flush=True)
        print("Chroma and Delta comparison outputs:", args.output_dir)
    else:
        print("Delta summary:", summary_path)


if __name__ == "__main__":
    main()
