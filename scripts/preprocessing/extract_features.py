"""Extract local CQT and Chroma features for the segment manifest."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import load_mono_audio, split_full_segments
from src.features import (
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_FMIN_HZ,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_BINS,
    DEFAULT_N_CHROMA,
    extract_cqt_and_chroma,
)


DEFAULT_SEGMENT_MANIFEST = Path(
    "data/processed/musicnet_small_segments_v1.csv"
)
DEFAULT_AUDIO_ROOT = Path("data/raw/musicnet")
DEFAULT_OUTPUT_DIR = Path("data/features/musicnet_small_v1")
DEFAULT_INDEX_NAME = "musicnet_small_features_v1.csv"

SEGMENT_FIELDS = [
    "segment_id",
    "track_id",
    "musicnet_id",
    "work_id",
    "split",
    "dataset_role",
    "query_type",
    "reference_track_id",
    "source_audio_relpath",
    "source_audio_seconds",
    "segment_index",
    "start_seconds",
    "end_seconds",
    "sample_rate",
    "num_samples",
]
FEATURE_FIELDS = [
    "feature_relpath",
    "cqt_bins",
    "cqt_frames",
    "chroma_bins",
    "chroma_frames",
    "hop_length",
    "fmin_hz",
    "bins_per_octave",
]
INDEX_FIELDS = SEGMENT_FIELDS + FEATURE_FIELDS


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def group_by_track(rows):
    """Group segment rows while keeping their first-seen track order."""
    groups = {}
    for row in rows:
        groups.setdefault(row["track_id"], []).append(row)
    return groups


def make_feature_row(segment_row, feature_relpath, cqt, chroma, hop_length, fmin_hz, bins_per_octave):
    """Add feature-file information to one segment row."""
    row = {field: segment_row.get(field, "") for field in SEGMENT_FIELDS}
    row.update(
        {
            "feature_relpath": feature_relpath,
            "cqt_bins": cqt.shape[0],
            "cqt_frames": cqt.shape[1],
            "chroma_bins": chroma.shape[0],
            "chroma_frames": chroma.shape[1],
            "hop_length": hop_length,
            "fmin_hz": round(fmin_hz, 6),
            "bins_per_octave": bins_per_octave,
        }
    )
    return row


def extract_for_rows(
    rows,
    audio_root,
    output_dir,
    sample_rate,
    segment_seconds,
    hop_length,
    fmin_hz,
    n_bins,
    bins_per_octave,
    n_chroma,
):
    """Extract features, loading each source track only once."""
    feature_rows = []
    groups = group_by_track(rows)
    for track_index, track_rows in enumerate(groups.values(), start=1):
        first_row = track_rows[0]
        audio_path = audio_root / Path(first_row["source_audio_relpath"])
        samples, actual_sample_rate = load_mono_audio(audio_path, sample_rate)
        segments = split_full_segments(
            samples,
            actual_sample_rate,
            segment_seconds,
        )
        for segment_row in track_rows:
            segment_index = int(segment_row["segment_index"])
            if segment_index >= len(segments):
                raise ValueError(
                    "Segment index is outside the source track: "
                    + segment_row["segment_id"]
                )
            segment = segments[segment_index]
            cqt, chroma = extract_cqt_and_chroma(
                segment,
                actual_sample_rate,
                hop_length=hop_length,
                fmin_hz=fmin_hz,
                n_bins=n_bins,
                bins_per_octave=bins_per_octave,
                n_chroma=n_chroma,
            )
            relative_feature_path = Path("segments") / (
                segment_row["segment_id"] + ".npz"
            )
            feature_path = output_dir / relative_feature_path
            feature_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                feature_path,
                cqt_db=cqt,
                chroma=chroma,
                sample_rate=actual_sample_rate,
                hop_length=hop_length,
                fmin_hz=fmin_hz,
                n_bins=n_bins,
                bins_per_octave=bins_per_octave,
                segment_id=segment_row["segment_id"],
            )
            feature_rows.append(
                make_feature_row(
                    segment_row,
                    relative_feature_path.as_posix(),
                    cqt,
                    chroma,
                    hop_length,
                    fmin_hz,
                    bins_per_octave,
                )
            )
        print("Processed tracks:", track_index, "/", len(groups))
    return feature_rows


def write_csv(path, rows):
    """Write the feature index as a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Extract local CQT and Chroma features for audio segments."
    )
    parser.add_argument(
        "--segment-manifest",
        type=Path,
        default=DEFAULT_SEGMENT_MANIFEST,
    )
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--segment-seconds", type=float, default=10.0)
    parser.add_argument("--hop-length", type=int, default=DEFAULT_HOP_LENGTH)
    parser.add_argument("--fmin-hz", type=float, default=DEFAULT_FMIN_HZ)
    parser.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    parser.add_argument(
        "--bins-per-octave",
        type=int,
        default=DEFAULT_BINS_PER_OCTAVE,
    )
    parser.add_argument("--n-chroma", type=int, default=DEFAULT_N_CHROMA)
    parser.add_argument(
        "--max-segments",
        type=int,
        default=None,
        help="Process only the first N rows for a quick check.",
    )
    args = parser.parse_args()

    if not args.segment_manifest.is_file():
        raise FileNotFoundError(str(args.segment_manifest))
    if not args.audio_root.is_dir():
        raise FileNotFoundError(str(args.audio_root))
    if args.max_segments is not None and args.max_segments <= 0:
        raise ValueError("max-segments must be positive")

    rows = read_csv(args.segment_manifest)
    if not rows:
        raise ValueError("The segment manifest is empty: " + str(args.segment_manifest))
    if args.max_segments is not None:
        rows = rows[: args.max_segments]

    feature_rows = extract_for_rows(
        rows,
        args.audio_root,
        args.output_dir,
        args.sample_rate,
        args.segment_seconds,
        args.hop_length,
        args.fmin_hz,
        args.n_bins,
        args.bins_per_octave,
        args.n_chroma,
    )
    index_path = args.output_dir / args.index_name
    write_csv(index_path, feature_rows)
    print("Segments processed:", len(feature_rows))
    print("Feature index:", index_path)


if __name__ == "__main__":
    main()
