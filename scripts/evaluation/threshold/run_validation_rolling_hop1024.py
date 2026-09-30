"""Run all validation queries against all 304 MusicNet works.

Uses full-recording Chroma at hop 1024, no transposition, and low-memory
subsequence DTW. Scores all references first, then restores paths for Top-5.
"""

import argparse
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
from src.dtw import frame_cosine_distance  # noqa: E402
from src.subsequence_dtw import align_cost_matrix, score_chroma_rolling  # noqa: E402


QUERY_MANIFEST = ROOT / "data/manifests/threshold_validation_provisional_v1.csv"
OLD_BASELINE = ROOT / "results/runs/threshold_validation_exhaustive_provisional_v1.csv"
DEFAULT_OUTPUT = ROOT / "results/runs/threshold_validation_rolling_hop1024_v1"
SUMMARY_FIELDS = ["query_id", "label", "source_dataset", "instrument", "target_work_id",
                  "old_top1_work_id", "old_target_rank", "top1_work_id", "top1_score",
                  "top5_work_ids", "target_rank", "target_score", "top1_correct",
                  "workers", "score_seconds", "total_seconds", "peak_rss_mb"]
PAIR_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score", "end_frame"]
PATH_FIELDS = ["query_id", "rank", "musicnet_id", "reference_work_id", "score",
               "start_seconds", "end_seconds"]


def score_reference(task):
    query_id, query, row = task
    score, end = score_chroma_rolling(query, load_reference(row))
    return {"query_id": query_id, "musicnet_id": row["musicnet_id"],
            "reference_work_id": row["work_id"], "score": score, "end_frame": end}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=8)
    parser.add_argument("--query-ids", nargs="*")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queries = [row for row in read_csv(QUERY_MANIFEST) if row["split"] == "validation"]
    if len(queries) != 100 or len({row["query_id"] for row in queries}) != 100:
        raise ValueError("Expected exactly 100 distinct validation queries")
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
        raise ValueError("Expected 304 distinct MusicNet references")
    if len({row["work_id"] for row in references}) != 304:
        raise ValueError("Expected one reference per work")
    if any(int(row["hop_length"]) != 1024 or int(row["sample_rate"]) != 22050
           for row in references):
        raise ValueError("Reference features must use 22050 Hz and hop 1024")

    old = (
        {row["query_id"]: row for row in read_csv(OLD_BASELINE)}
        if OLD_BASELINE.is_file() else {}
    )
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
        query = query_chroma(query_row)
        score_started = time.perf_counter()
        with PeakMemory() as memory:
            tasks = ((query_id, query, ref) for ref in references)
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
            reference_row = next(r for r in references if r["musicnet_id"] == winner["musicnet_id"])
            cost = frame_cosine_distance(query, load_reference(reference_row))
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
                          "start_seconds": round(int(path[0, 1]) * 1024 / 22050, 3),
                          "end_seconds": round((int(path[-1, 1]) + 1) * 1024 / 22050, 3)})
        write_csv(args.output_dir / (query_id + "_top5_paths.csv"), PATH_FIELDS, paths)

        target = query_row["target_work_id"]
        target_result = next((row for row in ranked if target and row["reference_work_id"] == target), None)
        if query_row["label"] == "in_library" and target_result is None:
            raise ValueError("Positive target not found in reference library: " + query_id)
        old_result = old.get(query_id, {})
        summary = {
            "query_id": query_id, "label": query_row["label"],
            "source_dataset": query_row["source_dataset"], "instrument": query_row["instrument"],
            "target_work_id": target,
            "old_top1_work_id": old_result.get("top1_work_id", ""),
            "old_target_rank": old_result.get("target_rank", ""),
            "top1_work_id": ranked[0]["reference_work_id"],
            "top1_score": ranked[0]["score"],
            "top5_work_ids": ";".join(row["reference_work_id"] for row in ranked[:5]),
            "target_rank": target_result["rank"] if target_result else "",
            "target_score": target_result["score"] if target_result else "",
            "top1_correct": int(ranked[0]["reference_work_id"] == target)
            if query_row["label"] == "in_library" else "",
            "workers": args.workers, "score_seconds": round(score_seconds, 3),
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(memory.peak_bytes / (1024 * 1024), 1),
        }
        summaries.append(summary)
        write_csv(summary_path, SUMMARY_FIELDS, summaries)
        print(f"{number}/{len(queries)} {query_id} {query_row['label']} "
              f"top1={ranked[0]['reference_work_id']} target_rank={summary['target_rank']} "
              f"score={score_seconds:.1f}s total={summary['total_seconds']:.1f}s "
              f"peak={summary['peak_rss_mb']:.0f}MB", flush=True)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
