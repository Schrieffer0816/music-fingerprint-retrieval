"""Check two held-out Canon guitar clips against the 305-work demo library.

These clips are for a supplemental check, not threshold selection.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.data.freeze_threshold_queries import export_audio  # noqa: E402
from scripts.evaluation.threshold.compare_validation_delta_hop1024 import (  # noqa: E402
    DELTA_HALF_WINDOW, HOP_LENGTH, score_reference,
)
from scripts.evaluation.threshold.rolling_dtw_utils import (  # noqa: E402
    REFERENCE_ROOT, load_reference, read_csv, write_csv,
)
from src.audio_io import load_mono_audio  # noqa: E402
from src.chroma_delta import chroma_delta  # noqa: E402
from src.dtw import frame_cosine_distance  # noqa: E402
from src.features import extract_cqt_and_chroma  # noqa: E402
from src.subsequence_dtw import align_cost_matrix  # noqa: E402


SOURCE = ROOT / "data/raw/canon/pachelbel_canon_guitar_aitua_trimmed_3p8s.wav"
REFERENCE_INDEX = REFERENCE_ROOT / "musicnet_canon_demo_full_features_v1.csv"
OUTPUT = ROOT / "results/runs/canon_aitua_guitar_305_check_v1"
CLIPS = [("AITUA_CANON_Q1", 30.0), ("AITUA_CANON_Q2", 120.0)]
TARGET_WORK = "canon_pachelbel_d_major"
FIELDS = [
    "query_id", "source_start_seconds", "source_end_seconds", "target_rank",
    "target_score", "top1_work_id", "top1_score", "top1_accepted_at_0p265",
    "top1_correct_and_accepted", "top5_work_ids", "target_start_seconds",
    "target_end_seconds",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 6, 8), default=8)
    args = parser.parse_args()
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    references = read_csv(REFERENCE_INDEX)
    if len(references) != 305 or len({row["work_id"] for row in references}) != 305:
        raise ValueError("Expected 305 distinct reference works")
    if any(int(row["hop_length"]) != HOP_LENGTH for row in references):
        raise ValueError("Reference features must use hop 1024")
    by_id = {row["musicnet_id"]: row for row in references}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for query_id, start in CLIPS:
        clip = OUTPUT / (query_id + ".wav")
        if not clip.exists():
            export_audio(SOURCE, start, clip)
        samples, sample_rate = load_mono_audio(clip, target_sample_rate=22050)
        if len(samples) != 30 * sample_rate:
            raise ValueError("Expected a 30-second query: " + query_id)
        _, chroma = extract_cqt_and_chroma(samples, sample_rate, hop_length=HOP_LENGTH)
        delta = chroma_delta(chroma, DELTA_HALF_WINDOW)
        tasks = ((query_id, delta, row) for row in references)
        if args.workers == 1:
            ranked = list(map(score_reference, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                ranked = list(pool.map(score_reference, tasks, chunksize=1))
        ranked.sort(key=lambda row: (row["score"], row["musicnet_id"]))
        if len(ranked) != 305:
            raise ValueError("Incomplete reference coverage")
        for rank, row in enumerate(ranked, start=1):
            row["rank"] = rank
        write_csv(
            OUTPUT / (query_id + "_pairs.csv"),
            ["query_id", "rank", "musicnet_id", "reference_work_id", "score", "end_frame"],
            ranked,
        )

        top_paths = []
        for row in ranked[:5]:
            reference = chroma_delta(load_reference(by_id[row["musicnet_id"]]),
                                     DELTA_HALF_WINDOW)
            cost = frame_cosine_distance(delta, reference) / 2.0
            alignment = align_cost_matrix(cost, subsequence=True,
                                          step_cost="covered_frames")
            if abs(alignment["score"] - row["score"]) > 1e-4:
                raise ValueError("Rolling score and restored path differ")
            path = alignment["path"]
            top_paths.append({
                "rank": row["rank"], "reference_work_id": row["reference_work_id"],
                "score": row["score"],
                "start_seconds": round(int(path[0, 1]) * HOP_LENGTH / sample_rate, 3),
                "end_seconds": round((int(path[-1, 1]) + 1) * HOP_LENGTH / sample_rate, 3),
            })
        write_csv(OUTPUT / (query_id + "_top5_paths.csv"),
                  ["rank", "reference_work_id", "score", "start_seconds", "end_seconds"],
                  top_paths)
        target = next(row for row in ranked if row["reference_work_id"] == TARGET_WORK)
        target_path = next((row for row in top_paths if row["reference_work_id"] == TARGET_WORK), None)
        accepted = ranked[0]["score"] <= 0.265
        summaries.append({
            "query_id": query_id, "source_start_seconds": start,
            "source_end_seconds": start + 30, "target_rank": target["rank"],
            "target_score": target["score"],
            "top1_work_id": ranked[0]["reference_work_id"],
            "top1_score": ranked[0]["score"],
            "top1_accepted_at_0p265": int(accepted),
            "top1_correct_and_accepted": int(accepted and target["rank"] == 1),
            "top5_work_ids": ";".join(row["reference_work_id"] for row in ranked[:5]),
            "target_start_seconds": target_path["start_seconds"] if target_path else "",
            "target_end_seconds": target_path["end_seconds"] if target_path else "",
        })
        print(f"{query_id}: target rank {target['rank']}, target score "
              f"{target['score']:.4f}, top-1 score {ranked[0]['score']:.4f}", flush=True)
    write_csv(OUTPUT / "summary.csv", FIELDS, summaries)
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
