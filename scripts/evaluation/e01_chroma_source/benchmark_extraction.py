"""Benchmark CQT-Chroma and STFT-Chroma extraction on the same audio set.

Both methods write only a Chroma matrix and the same small set of metadata.
The benchmark reports audio reading and segmentation, feature calculation,
feature-file writing, index writing, total wall time, and output size.
"""

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import librosa
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import load_mono_audio, split_full_segments
from src.features import (
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_FMIN_HZ,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_BINS,
    DEFAULT_N_CHROMA,
    DEFAULT_STFT_N_FFT,
    DEFAULT_STFT_WIN_LENGTH,
    DEFAULT_STFT_WINDOW,
    extract_cqt_and_chroma,
    extract_stft_and_chroma,
)


DEFAULT_SEGMENT_MANIFEST = Path("data/processed/musicnet_e14_medium_segments_v1.csv")
DEFAULT_AUDIO_ROOT = Path("data/raw/musicnet")
DEFAULT_OUTPUT_DIR = Path("results/runs/e1_feature_extraction_timing_v1")
REPRESENTATIONS = ("cqt", "stft")

INDEX_FIELDS = [
    "segment_id",
    "track_id",
    "work_id",
    "split",
    "dataset_role",
    "feature_relpath",
    "representation",
    "chroma_bins",
    "chroma_frames",
    "sample_rate",
    "hop_length",
]


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def group_by_track(rows):
    """Group rows by source track while preserving manifest order."""
    groups = {}
    for row in rows:
        groups.setdefault(row["track_id"], []).append(row)
    return groups


def extract_chroma(segment, sample_rate, representation, hop_length):
    """Run one of the two extraction methods and return only Chroma."""
    if representation == "cqt":
        _, chroma = extract_cqt_and_chroma(
            segment,
            sample_rate,
            hop_length=hop_length,
            fmin_hz=DEFAULT_FMIN_HZ,
            n_bins=DEFAULT_N_BINS,
            bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
            n_chroma=DEFAULT_N_CHROMA,
        )
        return chroma
    if representation == "stft":
        _, chroma = extract_stft_and_chroma(
            segment,
            sample_rate,
            hop_length=hop_length,
            n_fft=DEFAULT_STFT_N_FFT,
            win_length=DEFAULT_STFT_WIN_LENGTH,
            window=DEFAULT_STFT_WINDOW,
            n_chroma=DEFAULT_N_CHROMA,
        )
        return chroma
    raise ValueError("representation must be cqt or stft")


def warm_up(sample_rate, hop_length):
    """Load librosa's routines before starting the timed section."""
    samples = np.zeros(sample_rate, dtype=np.float32)
    for representation in REPRESENTATIONS:
        extract_chroma(samples, sample_rate, representation, hop_length)


def write_feature(path, chroma, segment_row, representation, sample_rate, hop_length):
    """Write the same array and metadata fields for both methods."""
    np.savez_compressed(
        path,
        chroma=np.asarray(chroma, dtype=np.float32),
        segment_id=segment_row["segment_id"],
        sample_rate=sample_rate,
        hop_length=hop_length,
        representation=representation,
    )


def write_index(path, rows):
    """Write the common feature index."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def output_bytes(path):
    """Return the bytes of all files below one output directory."""
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def benchmark_representation(
    rows,
    audio_root,
    output_root,
    representation,
    sample_rate,
    segment_seconds,
    hop_length,
):
    """Benchmark one representation using the same source rows."""
    started = time.perf_counter()
    representation_root = output_root / representation
    representation_root.mkdir(parents=True, exist_ok=True)
    feature_root = representation_root / "segments"
    feature_root.mkdir(parents=True, exist_ok=True)
    groups = group_by_track(rows)
    index_rows = []
    audio_read_seconds = 0.0
    feature_compute_seconds = 0.0
    feature_file_write_seconds = 0.0

    for track_rows in groups.values():
        first_row = track_rows[0]
        audio_path = audio_root / Path(first_row["source_audio_relpath"])
        read_started = time.perf_counter()
        samples, actual_sample_rate = load_mono_audio(audio_path, sample_rate)
        segments = split_full_segments(samples, actual_sample_rate, segment_seconds)
        audio_read_seconds += time.perf_counter() - read_started

        for segment_row in track_rows:
            segment_index = int(segment_row["segment_index"])
            if segment_index >= len(segments):
                raise ValueError("Segment is outside source track: " + segment_row["segment_id"])
            compute_started = time.perf_counter()
            chroma = extract_chroma(
                segments[segment_index], actual_sample_rate, representation, hop_length
            )
            feature_compute_seconds += time.perf_counter() - compute_started
            if chroma.shape[0] != DEFAULT_N_CHROMA or not np.isfinite(chroma).all():
                raise ValueError("Invalid Chroma result: " + segment_row["segment_id"])

            relative_path = Path("segments") / (segment_row["segment_id"] + ".npz")
            write_started = time.perf_counter()
            write_feature(
                representation_root / relative_path,
                chroma,
                segment_row,
                representation,
                actual_sample_rate,
                hop_length,
            )
            feature_file_write_seconds += time.perf_counter() - write_started
            index_rows.append(
                {
                    "segment_id": segment_row["segment_id"],
                    "track_id": segment_row["track_id"],
                    "work_id": segment_row["work_id"],
                    "split": segment_row["split"],
                    "dataset_role": segment_row["dataset_role"],
                    "feature_relpath": relative_path.as_posix(),
                    "representation": representation,
                    "chroma_bins": chroma.shape[0],
                    "chroma_frames": chroma.shape[1],
                    "sample_rate": actual_sample_rate,
                    "hop_length": hop_length,
                }
            )

    index_started = time.perf_counter()
    write_index(representation_root / "features_index.csv", index_rows)
    index_write_seconds = time.perf_counter() - index_started
    total_seconds = time.perf_counter() - started
    total_bytes = output_bytes(representation_root)
    npz_bytes = sum(
        item.stat().st_size for item in feature_root.glob("*.npz")
    )
    index_bytes = (representation_root / "features_index.csv").stat().st_size
    return {
        "representation": representation,
        "track_count": len(groups),
        "segment_count": len(index_rows),
        "sample_rate": sample_rate,
        "segment_seconds": segment_seconds,
        "hop_length": hop_length,
        "chroma_shape": "12x431",
        "audio_read_and_segment_seconds": round(audio_read_seconds, 6),
        "feature_compute_seconds": round(feature_compute_seconds, 6),
        "feature_file_write_seconds": round(feature_file_write_seconds, 6),
        "index_write_seconds": round(index_write_seconds, 6),
        "file_write_seconds": round(feature_file_write_seconds + index_write_seconds, 6),
        "total_wall_seconds": round(total_seconds, 6),
        "npz_bytes": npz_bytes,
        "index_bytes": index_bytes,
        "total_output_bytes": total_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-manifest", type=Path, default=DEFAULT_SEGMENT_MANIFEST)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--segment-seconds", type=float, default=10.0)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--max-segments", type=int, default=None)
    args = parser.parse_args()

    if not args.segment_manifest.is_file():
        raise FileNotFoundError(str(args.segment_manifest))
    if not args.audio_root.is_dir():
        raise FileNotFoundError(str(args.audio_root))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Use a new or empty output directory: " + str(args.output_dir))
    if args.max_segments is not None and args.max_segments <= 0:
        raise ValueError("max-segments must be positive")

    rows = read_csv(args.segment_manifest)
    if args.max_segments is not None:
        rows = rows[: args.max_segments]
    if not rows:
        raise ValueError("The segment manifest is empty")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    warm_up(args.sample_rate, args.hop_length)
    summaries = []
    for representation in REPRESENTATIONS:
        summaries.append(
            benchmark_representation(
                rows,
                args.audio_root,
                args.output_dir,
                representation,
                args.sample_rate,
                args.segment_seconds,
                args.hop_length,
            )
        )
    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print("Completed:", summary_path)
    for summary in summaries:
        print(summary["representation"], summary["total_wall_seconds"], "seconds")


if __name__ == "__main__":
    main()
