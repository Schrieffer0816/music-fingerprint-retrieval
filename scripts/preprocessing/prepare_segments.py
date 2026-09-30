"""Create a local manifest for fixed-length audio segments.

The script reads the frozen track manifest and local MusicNet WAV files. It
does not copy or commit audio. Short final tails are dropped so every output
segment has exactly the configured length.
"""

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_io import load_mono_audio, split_full_segments


DEFAULT_MANIFEST = Path("data/manifests/musicnet_small_frozen_v1.csv")
DEFAULT_AUDIO_ROOT = Path("data/raw/musicnet")
DEFAULT_OUTPUT = Path("data/processed/musicnet_small_segments_v1.csv")

OUTPUT_FIELDS = [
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


def read_manifest(path):
    """Read the frozen CSV manifest."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def make_segment_rows(track_row, audio_root, sample_rate, segment_seconds):
    """Read one track and return one row for each complete segment."""
    audio_path = audio_root / Path(track_row["audio_relpath"])
    samples, actual_sample_rate = load_mono_audio(audio_path, sample_rate)
    segments = split_full_segments(
        samples,
        actual_sample_rate,
        segment_seconds,
    )
    if not segments:
        raise ValueError(
            "Track is shorter than one full segment: " + track_row["track_id"]
        )

    rows = []
    for index, segment in enumerate(segments):
        start_seconds = index * len(segment) / actual_sample_rate
        end_seconds = start_seconds + len(segment) / actual_sample_rate
        rows.append(
            {
                "segment_id": track_row["track_id"] + "_seg_" + f"{index:04d}",
                "track_id": track_row["track_id"],
                "musicnet_id": track_row["musicnet_id"],
                "work_id": track_row["work_id"],
                "split": track_row.get("split", ""),
                "dataset_role": track_row.get("dataset_role", ""),
                "query_type": track_row.get("query_type", ""),
                "reference_track_id": track_row.get("reference_track_id", ""),
                "source_audio_relpath": track_row["audio_relpath"],
                "source_audio_seconds": track_row.get("audio_seconds", ""),
                "segment_index": index,
                "start_seconds": round(start_seconds, 3),
                "end_seconds": round(end_seconds, 3),
                "sample_rate": actual_sample_rate,
                "num_samples": len(segment),
            }
        )
    return rows


def build_segment_manifest(manifest_rows, audio_root, sample_rate, segment_seconds):
    """Build and validate the local segment manifest."""
    segment_rows = []
    seen_ids = set()
    for track_row in manifest_rows:
        rows = make_segment_rows(
            track_row,
            audio_root,
            sample_rate,
            segment_seconds,
        )
        for row in rows:
            if row["segment_id"] in seen_ids:
                raise ValueError("Duplicate segment ID: " + row["segment_id"])
            seen_ids.add(row["segment_id"])
        segment_rows.extend(rows)
    return segment_rows


def write_csv(path, rows):
    """Write segment rows as a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Create a local manifest of complete fixed-length audio segments."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--segment-seconds", type=float, default=10.0)
    parser.add_argument(
        "--split-override",
        choices=["reference"],
        help="Mark every input track as a reference without changing its source manifest.",
    )
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(str(args.manifest))
    if not args.audio_root.is_dir():
        raise FileNotFoundError(str(args.audio_root))

    manifest_rows = read_manifest(args.manifest)
    if not manifest_rows:
        raise ValueError("The input manifest is empty: " + str(args.manifest))
    if args.split_override:
        manifest_rows = [
            {**row, "split": args.split_override, "dataset_role": args.split_override}
            for row in manifest_rows
        ]

    segment_rows = build_segment_manifest(
        manifest_rows,
        args.audio_root,
        args.sample_rate,
        args.segment_seconds,
    )
    write_csv(args.output, segment_rows)
    print("Tracks processed:", len(manifest_rows))
    print("Segments written:", len(segment_rows))
    print("Sample rate:", args.sample_rate)
    print("Segment seconds:", args.segment_seconds)
    print("Segment manifest:", args.output)


if __name__ == "__main__":
    main()
