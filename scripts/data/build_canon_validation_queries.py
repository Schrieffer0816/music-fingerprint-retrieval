"""Add two Canon guitar clips to a new copy of the 100-query validation list."""

import csv
import sys
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.freeze_threshold_queries import (  # noqa: E402
    FIELDS, export_audio, file_hash, read_rows,
)


OLD_MANIFEST = ROOT / "data/manifests/threshold_validation_provisional_v1.csv"
TEST_MANIFEST = ROOT / "data/manifests/threshold_test_provisional_v1.csv"
NEW_MANIFEST = ROOT / "data/manifests/threshold_validation_canon_v2.csv"
SOURCE_RELPATH = "data/raw/gaps/GAPS/audio/365_4y1wc.wav"
SOURCE_ID = "365_4y1wc"
CANON_WORK_ID = "canon_pachelbel_d_major"
CLIPS = [("POS_CANON_Q1", 30.0), ("POS_CANON_Q2", 120.0)]


def main():
    old_rows = read_rows(OLD_MANIFEST)
    test_rows = read_rows(TEST_MANIFEST)
    if (len(old_rows) != 100 or len({row["query_id"] for row in old_rows}) != 100
            or sum(row["label"] == "in_library" for row in old_rows) != 40
            or sum(row["label"] == "out_of_library" for row in old_rows) != 60):
        raise ValueError("Expected the original 40-positive, 60-negative validation list")
    if any(row["source_recording_id"] == SOURCE_ID for row in old_rows + test_rows):
        raise ValueError("Canon source already appears in validation or test data")

    source = ROOT / SOURCE_RELPATH
    info = sf.info(source)
    if info.duration < max(start + 30 for _, start in CLIPS):
        raise ValueError("Canon source is too short for the chosen clips")
    spans = sorted((start, start + 30) for _, start in CLIPS)
    if any(previous[1] > current[0] for previous, current in zip(spans, spans[1:])):
        raise ValueError("Canon query clips must not overlap")

    new_rows = []
    for query_id, start in CLIPS:
        clip_relpath = f"data/processed/threshold_query_candidates_v2/validation/{query_id}.wav"
        clip = ROOT / clip_relpath
        if not clip.exists():
            export_audio(source, start, clip)
            print("Created clip:", clip)
        clip_info = sf.info(clip)
        if (clip_info.channels != 1 or clip_info.samplerate != 22050
                or clip_info.frames != 661500):
            raise ValueError("Clip is not 30-second mono 22050 Hz: " + query_id)
        new_rows.append({
            "query_id": query_id, "split": "validation", "label": "in_library",
            "candidate_id": "POS_CANON", "source_dataset": "GAPS",
            "source_recording_id": SOURCE_ID, "instrument": "guitar",
            "composition_group": "Pachelbel P.37", "movement_or_piece": "Canon",
            "target_work_id": CANON_WORK_ID,
            "source_audio_relpath": SOURCE_RELPATH,
            "start_seconds": f"{start:.3f}", "end_seconds": f"{start + 30:.3f}",
            "query_audio_relpath": clip_relpath,
            "query_audio_sha256": file_hash(clip),
            "source_review_status": "metadata_match_pending_listening",
            "clip_review_status": "needs_listening_review",
        })

    rows = old_rows + new_rows
    if len({row["query_id"] for row in rows}) != 102:
        raise ValueError("Validation query IDs are not unique")
    if len({row["query_audio_sha256"] for row in rows}) != 102:
        raise ValueError("Validation query audio hashes are not unique")
    if NEW_MANIFEST.exists():
        if read_rows(NEW_MANIFEST) != rows:
            raise ValueError("Existing v2 manifest differs; do not overwrite it")
        print("Reused manifest:", NEW_MANIFEST)
    else:
        with NEW_MANIFEST.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print("Created manifest:", NEW_MANIFEST)
    print("Validation queries:", len(rows))


if __name__ == "__main__":
    main()
