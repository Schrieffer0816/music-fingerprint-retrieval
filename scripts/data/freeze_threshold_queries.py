"""Build provisional threshold-query manifests from the tracked selection list.

Source recordings must be downloaded separately. Existing audio is never overwritten.
"""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/manifests/threshold_query_candidates_provisional_v1.csv"
REFERENCE = ROOT / "data/manifests/musicnet_reference_full_v1.csv"
OUTPUT_DIR = ROOT / "data/manifests"

FIELDS = [
    "query_id", "split", "label", "candidate_id", "source_dataset",
    "source_recording_id", "instrument", "composition_group",
    "movement_or_piece", "target_work_id", "source_audio_relpath",
    "start_seconds", "end_seconds", "query_audio_relpath",
    "query_audio_sha256", "source_review_status", "clip_review_status",
]


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def export_audio(source_audio, start_seconds, query_audio):
    """Cut the recorded interval and save a mono 22,050 Hz PCM WAV."""
    import librosa
    import numpy as np

    with sf.SoundFile(source_audio) as audio:
        first_frame = round(start_seconds * audio.samplerate)
        audio.seek(first_frame)
        frame_count = round(30 * audio.samplerate)
        samples = audio.read(frame_count, dtype="float32", always_2d=True)
        if len(samples) != frame_count:
            raise ValueError("Source recording is too short: " + str(source_audio))
        mono = samples.mean(axis=1)
        if not np.isfinite(mono).all():
            raise ValueError("Non-finite audio: " + str(source_audio))
        if audio.samplerate != 22050:
            mono = librosa.resample(mono, orig_sr=audio.samplerate, target_sr=22050)
    if len(mono) != 661500:
        raise ValueError("Resampled clip is not 30 seconds: " + str(source_audio))
    query_audio.parent.mkdir(parents=True, exist_ok=True)
    with query_audio.open("xb") as file:
        sf.write(file, mono, 22050, subtype="PCM_16", format="WAV")


def check_counts(rows):
    expected = {
        ("validation", "positive_in_library"): 40,
        ("validation", "negative_out_of_library"): 60,
        ("test", "positive_in_library"): 40,
        ("test", "negative_out_of_library"): 60,
    }
    actual = Counter((row["split_assignment"], row["candidate_type"]) for row in rows)
    if actual != expected:
        raise ValueError("Unexpected split and label counts: " + str(actual))
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate query_id")

    by_candidate = defaultdict(list)
    for row in rows:
        by_candidate[row["candidate_id"]].append(row)
    if any(len(group) != 2 for group in by_candidate.values()):
        raise ValueError("Each assigned candidate must have two query clips")
    for candidate_id, group in by_candidate.items():
        first, second = sorted(group, key=lambda item: float(item["start_seconds"]))
        if first["source_audio_relpath"] == second["source_audio_relpath"]:
            if float(first["end_seconds"]) > float(second["start_seconds"]) + 0.001:
                raise ValueError("Overlapping clips: " + candidate_id)

    for field in ("source_audio_relpath", "work_group"):
        splits = defaultdict(set)
        for row in rows:
            splits[row[field]].add(row["split_assignment"])
        shared = [name for name, values in splits.items() if len(values) > 1]
        if shared:
            raise ValueError("Across-split overlap in " + field + ": " + str(shared))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-index", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--write-missing-audio", action="store_true")
    args = parser.parse_args()
    source_rows = read_rows(args.candidate_index)
    if len(source_rows) != 206:
        raise ValueError("Expected 206 query candidates, including 6 reserve clips")
    if Counter(row["split_assignment"] for row in source_rows)["reserve"] != 6:
        raise ValueError("Expected 6 reserve clips")
    candidates = [
        row for row in source_rows
        if row["split_assignment"] in ("validation", "test")
    ]
    check_counts(candidates)
    reference_ids = {row["work_id"] for row in read_rows(REFERENCE)}
    outputs = {
        "validation": args.output_dir / "threshold_validation_provisional_v1.csv",
        "test": args.output_dir / "threshold_test_provisional_v1.csv",
    }
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(str(path))

    frozen = {"validation": [], "test": []}
    audio_hashes = set()
    for row in candidates:
        positive = row["candidate_type"] == "positive_in_library"
        target_id = row["musicnet_work_id"]
        if positive and target_id not in reference_ids:
            raise ValueError("Missing reference work_id: " + row["query_id"])
        if not positive and target_id:
            raise ValueError("Negative has a reference work_id: " + row["query_id"])

        source_audio = ROOT / row["source_audio_relpath"]
        query_audio = ROOT / row["query_audio_relpath"]
        if not source_audio.is_file():
            raise FileNotFoundError(str(source_audio))
        if not query_audio.is_file():
            if not args.write_missing_audio:
                raise FileNotFoundError(str(query_audio))
            export_audio(source_audio, float(row["start_seconds"]), query_audio)
        info = sf.info(query_audio)
        if info.channels != 1 or info.samplerate != 22050 or info.frames != 661500:
            raise ValueError("Query is not 30-second mono 22050 Hz: " + row["query_id"])
        if abs(float(row["end_seconds"]) - float(row["start_seconds"]) - 30) > 0.002:
            raise ValueError("Invalid source interval: " + row["query_id"])
        audio_digest = file_hash(query_audio)
        if audio_digest in audio_hashes:
            raise ValueError("Duplicate query audio: " + row["query_id"])
        audio_hashes.add(audio_digest)

        frozen[row["split_assignment"]].append({
            "query_id": row["query_id"],
            "split": row["split_assignment"],
            "label": "in_library" if positive else "out_of_library",
            "candidate_id": row["candidate_id"],
            "source_dataset": row["source_dataset"],
            "source_recording_id": row["source_recording_id"],
            "instrument": row["instrument"],
            "composition_group": row["work_group"],
            "movement_or_piece": row["movement_or_piece"],
            "target_work_id": target_id,
            "source_audio_relpath": row["source_audio_relpath"],
            "start_seconds": row["start_seconds"],
            "end_seconds": row["end_seconds"],
            "query_audio_relpath": row["query_audio_relpath"],
            "query_audio_sha256": audio_digest,
            "source_review_status": row["source_review_status"],
            "clip_review_status": row["review_status"],
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, path in outputs.items():
        with path.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(frozen[split])
        print(split, len(frozen[split]), path)
    print("source_manifest_sha256", file_hash(args.candidate_index))
    print("reference_manifest_sha256", file_hash(REFERENCE))


if __name__ == "__main__":
    main()
