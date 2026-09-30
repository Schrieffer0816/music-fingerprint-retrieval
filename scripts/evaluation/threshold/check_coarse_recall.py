"""Check coarse-screening recall on provisional validation positives only.

This checks whether the correct work survives screening. It does not run DTW,
select an acceptance threshold, or use the independent test queries.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_io import load_mono_audio, split_full_segments
from src.coarse_screening import rank_query_work_candidates, summarize_chroma
from src.features import extract_cqt_and_chroma


RECALL_K = (10, 20, 50, 100)
FIELDS = [
    "query_id", "source_dataset", "instrument", "target_work_id",
    "target_rank", "hit_at_10", "hit_at_20", "hit_at_50", "hit_at_100",
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_reference_summaries(rows, feature_root):
    summaries = {}
    for row in rows:
        feature_path = feature_root / row["feature_relpath"]
        with np.load(feature_path, allow_pickle=False) as data:
            summaries[row["segment_id"]] = summarize_chroma(data["chroma"])
    return summaries


def make_query_rows(query, sample_rate):
    audio_path = ROOT / query["query_audio_relpath"]
    digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    if digest != query["query_audio_sha256"]:
        raise ValueError("Query audio hash changed: " + query["query_id"])
    samples, _ = load_mono_audio(audio_path, sample_rate)
    segments = split_full_segments(samples, sample_rate, 10.0)
    if len(segments) != 3:
        raise ValueError("Expected three 10-second segments: " + query["query_id"])
    rows = []
    summaries = {}
    for index, segment in enumerate(segments):
        segment_id = query["query_id"] + "_seg_" + f"{index:04d}"
        _, chroma = extract_cqt_and_chroma(segment, sample_rate, hop_length=512)
        summaries[segment_id] = summarize_chroma(chroma)
        rows.append({
            "segment_id": segment_id,
            "track_id": query["query_id"],
            "work_id": query["target_work_id"],
            "split": "validation",
            "start_seconds": index * 10,
        })
    return rows, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-index", type=Path,
        default=Path("data/features/musicnet_reference_full_cqt_hop512_v1/musicnet_reference_full_features_v1.csv"),
    )
    parser.add_argument(
        "--feature-root", type=Path,
        default=Path("data/features/musicnet_reference_full_cqt_hop512_v1"),
    )
    parser.add_argument(
        "--validation-manifest", type=Path,
        default=Path("data/manifests/threshold_validation_provisional_v1.csv"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/runs/threshold_full_reference_coarse_recall_v1.csv"),
    )
    parser.add_argument("--max-queries", type=int)
    args = parser.parse_args()

    reference_rows = read_csv(args.feature_index)
    if not reference_rows or any(row["split"] != "reference" for row in reference_rows):
        raise ValueError("Feature index must contain reference segments only")
    reference_works = {row["work_id"] for row in reference_rows}
    if len(reference_works) != 304 or len(reference_rows) != 11001:
        raise ValueError("Expected the 304-work, 11,001-segment reference library")
    if any(
        row["representation"] != "cqt"
        or row["hop_length"] != "512"
        or row["chroma_bins"] != "12"
        for row in reference_rows
    ):
        raise ValueError("Reference features must be CQT Chroma with hop length 512")
    queries = [
        row for row in read_csv(args.validation_manifest)
        if row["split"] == "validation" and row["label"] == "in_library"
    ]
    if not queries or any(row["target_work_id"] not in reference_works for row in queries):
        raise ValueError("A positive target is absent from the reference library")
    if args.max_queries is not None:
        if args.max_queries <= 0:
            raise ValueError("max-queries must be positive")
        queries = queries[:args.max_queries]

    print("Loading reference Chroma summaries:", len(reference_rows), flush=True)
    summaries = load_reference_summaries(reference_rows, args.feature_root)
    results = []
    for index, query in enumerate(queries, start=1):
        query_rows, query_summaries = make_query_rows(query, 22050)
        summaries.update(query_summaries)
        ranked = rank_query_work_candidates(query_rows, reference_rows, summaries)
        target_rank = next(
            row["candidate_rank"] for row in ranked
            if row["reference_work_id"] == query["target_work_id"]
        )
        result = {
            "query_id": query["query_id"],
            "source_dataset": query["source_dataset"],
            "instrument": query["instrument"],
            "target_work_id": query["target_work_id"],
            "target_rank": target_rank,
        }
        for k in RECALL_K:
            result["hit_at_" + str(k)] = int(target_rank <= k)
        results.append(result)
        for segment_id in query_summaries:
            del summaries[segment_id]
        print("Processed validation queries:", index, "/", len(queries), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    print("Reference works:", len(reference_works))
    for k in RECALL_K:
        hits = sum(row["hit_at_" + str(k)] for row in results)
        print("Recall@" + str(k) + ":", hits, "/", len(results))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
