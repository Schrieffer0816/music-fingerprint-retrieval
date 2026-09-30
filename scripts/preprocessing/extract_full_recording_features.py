"""Extract CQT and Chroma from complete MusicNet reference recordings.

This script keeps each recording continuous for later subsequence DTW. It
does not create 10-second segments or change the existing segment features.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import load_mono_audio  # noqa: E402
from src.features import (  # noqa: E402
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_FMIN_HZ,
    DEFAULT_N_BINS,
    extract_cqt_and_chroma,
)


DEFAULT_MANIFEST = Path("data/manifests/musicnet_reference_full_v1.csv")
DEFAULT_AUDIO_ROOT = Path("data/raw/musicnet")
DEFAULT_OUTPUT_DIR = Path("data/features/musicnet_reference_full_cqt_hop1024_v1")
INDEX_NAME = "musicnet_reference_full_features_v1.csv"
SAMPLE_RATE = 22050
HOP_LENGTH = 1024
FIELDS = [
    "work_id", "track_id", "musicnet_id", "dataset_role", "audio_relpath",
    "audio_seconds", "feature_relpath", "sample_rate", "num_samples",
    "hop_length", "cqt_bins", "chroma_bins", "frames", "fmin_hz",
    "bins_per_octave", "source_size", "source_mtime_ns",
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_index(path, rows):
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def inspect_feature(path, source_path):
    """Check a saved feature before reusing it in a resumed run."""
    source_stat = source_path.stat()
    with np.load(path, allow_pickle=False) as feature:
        cqt = feature["cqt_db"]
        chroma = feature["chroma"]
        sample_rate = int(feature["sample_rate"])
        hop_length = int(feature["hop_length"])
        num_samples = int(feature["num_samples"])
        source_size = int(feature["source_size"])
        source_mtime_ns = int(feature["source_mtime_ns"])
    if (
        cqt.ndim != 2 or chroma.ndim != 2
        or cqt.shape[0] != DEFAULT_N_BINS or chroma.shape[0] != 12
        or cqt.shape[1] != chroma.shape[1]
        or not np.isfinite(cqt).all() or not np.isfinite(chroma).all()
        or sample_rate != SAMPLE_RATE or hop_length != HOP_LENGTH
        or source_size != source_stat.st_size
        or source_mtime_ns != source_stat.st_mtime_ns
    ):
        raise ValueError("Saved feature does not match its source or settings: " + str(path))
    return num_samples, cqt.shape[1], source_stat


def make_index_row(source_row, relative_path, num_samples, frames, source_stat):
    return {
        "work_id": source_row["work_id"],
        "track_id": source_row["track_id"],
        "musicnet_id": source_row["musicnet_id"],
        "dataset_role": "reference",
        "audio_relpath": source_row["audio_relpath"],
        "audio_seconds": source_row["audio_seconds"],
        "feature_relpath": relative_path.as_posix(),
        "sample_rate": SAMPLE_RATE,
        "num_samples": num_samples,
        "hop_length": HOP_LENGTH,
        "cqt_bins": DEFAULT_N_BINS,
        "chroma_bins": 12,
        "frames": frames,
        "fmin_hz": DEFAULT_FMIN_HZ,
        "bins_per_octave": DEFAULT_BINS_PER_OCTAVE,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
    }


def extract_one(source_path, feature_path):
    samples, sample_rate = load_mono_audio(source_path, SAMPLE_RATE)
    cqt, chroma = extract_cqt_and_chroma(
        samples, sample_rate, hop_length=HOP_LENGTH
    )
    source_stat = source_path.stat()
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = feature_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        cqt_db=cqt,
        chroma=chroma,
        sample_rate=sample_rate,
        hop_length=HOP_LENGTH,
        num_samples=len(samples),
        fmin_hz=DEFAULT_FMIN_HZ,
        bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
        source_size=source_stat.st_size,
        source_mtime_ns=source_stat.st_mtime_ns,
    )
    temporary.replace(feature_path)
    return len(samples), chroma.shape[1], source_stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-tracks", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_tracks is not None and args.max_tracks <= 0:
        raise ValueError("max-tracks must be positive")
    source_rows = read_csv(args.manifest)
    if not source_rows:
        raise ValueError("The reference manifest is empty")
    ids = [row["musicnet_id"] for row in source_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("The reference manifest has duplicate musicnet_id values")
    for row in source_rows:
        source_path = args.audio_root / row["audio_relpath"]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
    if args.max_tracks is not None:
        source_rows = source_rows[: args.max_tracks]

    output_index = args.output_dir / INDEX_NAME
    if output_index.exists() and not args.resume:
        raise FileExistsError(str(output_index) + " (use --resume)")
    existing_rows = read_csv(output_index) if output_index.exists() else []
    existing = {row["musicnet_id"]: row for row in existing_rows}
    if len(existing) != len(existing_rows):
        raise ValueError("Existing feature index contains duplicate IDs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    finished = []
    for number, row in enumerate(source_rows, start=1):
        started = time.perf_counter()
        relative_path = Path("tracks") / ("musicnet_" + row["musicnet_id"] + ".npz")
        feature_path = args.output_dir / relative_path
        source_path = args.audio_root / row["audio_relpath"]
        if feature_path.exists():
            if not args.resume:
                raise FileExistsError(str(feature_path) + " (use --resume)")
            num_samples, frames, source_stat = inspect_feature(feature_path, source_path)
            status = "reused"
        else:
            if row["musicnet_id"] in existing:
                raise FileNotFoundError("Index refers to a missing feature: " + str(feature_path))
            num_samples, frames, source_stat = extract_one(source_path, feature_path)
            status = "created"
        index_row = make_index_row(row, relative_path, num_samples, frames, source_stat)
        if row["musicnet_id"] in existing and existing[row["musicnet_id"]] != {
            key: str(value) for key, value in index_row.items()
        }:
            raise ValueError("Existing index differs from the source: " + row["musicnet_id"])
        finished.append(index_row)
        write_index(output_index, finished)
        print(
            f"{number}/{len(source_rows)} {row['musicnet_id']} {status} "
            f"frames={frames} elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
    print("Feature index:", output_index)


if __name__ == "__main__":
    main()
