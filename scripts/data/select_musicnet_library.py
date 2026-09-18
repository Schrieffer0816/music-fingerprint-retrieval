"""Step 1: create MusicNet reference and alternate-query manifests.

This is a small, easy-to-read metadata script. It reads the original
MusicNet metadata and checks matching WAV files, but it never copies audio.
It applies only a generic, reproducible de-duplication rule: within each
composer/catalogue/movement group, the lowest numeric MusicNet ID is the
provisional reference and the other records are alternate-query candidates.
"""

import argparse
import csv
import hashlib
import struct
from pathlib import Path


def read_metadata(path):
    """Read the metadata CSV and return a list of rows."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def work_key(row):
    """Use composer, catalogue number and full movement as the work key."""
    composer = row["composer"].strip().lower()
    catalogue = row["catalog_name"].strip().lower()
    movement = row["movement"].strip().lower()
    return composer + " | " + catalogue + " | " + movement


def inspect_wav(path):
    """Check basic WAV information without decoding the complete audio."""
    with path.open("rb") as file:
        header = file.read(12)
        if header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("Not a RIFF/WAVE file: " + str(path))

        format_info = None
        data_size = None
        while True:
            chunk_header = file.read(8)
            if chunk_header == b"":
                break
            if len(chunk_header) != 8:
                raise ValueError("Truncated WAV chunk header: " + str(path))

            chunk_name, chunk_size = struct.unpack("<4sI", chunk_header)
            chunk_start = file.tell()
            if chunk_start + chunk_size > path.stat().st_size:
                raise ValueError("Truncated WAV chunk: " + str(path))

            if chunk_name == b"fmt ":
                format_info = struct.unpack("<HHIIHH", file.read(16))
            elif chunk_name == b"data":
                data_size = chunk_size

            # WAV chunks are padded to an even number of bytes.
            file.seek(chunk_start + chunk_size + chunk_size % 2)

        if format_info is None or data_size is None:
            raise ValueError("WAV has no format or data chunk: " + str(path))

        audio_format, channels, sample_rate, byte_rate, block_align, bits = format_info
        if audio_format not in (1, 3):
            raise ValueError("Unsupported WAV format: " + str(path))
        if channels <= 0 or sample_rate <= 0 or byte_rate <= 0:
            raise ValueError("Empty WAV information: " + str(path))
        if block_align <= 0 or data_size <= 0:
            raise ValueError("Empty WAV data: " + str(path))
        if data_size % block_align != 0 or byte_rate != sample_rate * block_align:
            raise ValueError("Inconsistent WAV frame layout: " + str(path))

        seconds = data_size / byte_rate
        return seconds, sample_rate, channels


def find_audio(audio_root, musicnet_id):
    """Find one WAV in MusicNet's train_data or test_data directory."""
    possible_paths = [
        audio_root / "train_data" / (musicnet_id + ".wav"),
        audio_root / "test_data" / (musicnet_id + ".wav"),
    ]
    found_paths = []
    for path in possible_paths:
        if path.is_file():
            found_paths.append(path)
    if len(found_paths) != 1:
        raise ValueError(
            "Expected one audio file for " + musicnet_id
            + ", found " + str(len(found_paths))
        )
    return found_paths[0]


def smallest_id_row(rows):
    """Return the row with the smallest numeric MusicNet ID."""
    answer = rows[0]
    for row in rows[1:]:
        if int(row["id"]) < int(answer["id"]):
            answer = row
    return answer


def musicnet_id_number(row):
    """Turn the text ID in a metadata row into a number for sorting."""
    return int(row["id"])


def make_record(row, audio_root):
    """Create one manifest row from one metadata row."""
    key = work_key(row)
    work_id = "mn_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    audio_path = find_audio(audio_root, row["id"])
    seconds, sample_rate, channels = inspect_wav(audio_path)

    record = {
        "work_id": work_id,
        "track_id": "musicnet_" + row["id"],
        "musicnet_id": row["id"],
        "split": "unassigned",
        "composer": row["composer"],
        "composition": row["composition"],
        "catalog_name": row["catalog_name"],
        "movement": row["movement"],
        "ensemble": row["ensemble"],
        "source": row["source"],
        "transcriber": row["transcriber"],
        "audio_seconds": round(seconds, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "audio_relpath": audio_path.relative_to(audio_root).as_posix(),
        "license_status": "pending_source_review",
    }
    return record


def write_csv(path, rows):
    """Write a list of dictionaries to a UTF-8 CSV file."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Step 1: build full MusicNet candidate manifests.")
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests"))
    args = parser.parse_args()

    metadata_rows = read_metadata(args.metadata)
    rows_by_id = {}
    for row in metadata_rows:
        if row["id"] in rows_by_id:
            raise ValueError("Duplicate metadata ID: " + row["id"])
        rows_by_id[row["id"]] = row

    groups = {}
    for row in metadata_rows:
        key = work_key(row)
        if key not in groups:
            groups[key] = []
        groups[key].append(row)

    references = []
    queries = []
    for key in sorted(groups):
        members = groups[key]
        row = smallest_id_row(members)
        references.append(
            make_record(
                row,
                args.audio_root,
            )
        )

        alternatives = members
        alternatives = sorted(alternatives, key=musicnet_id_number)
        for alternate in alternatives:
            if alternate["id"] == row["id"]:
                continue
            queries.append(
                make_record(
                    alternate,
                    args.audio_root,
                )
            )

    reference_tracks = set()
    for row in references:
        reference_tracks.add(row["track_id"])
    query_tracks = set()
    for row in queries:
        query_tracks.add(row["track_id"])
    if reference_tracks & query_tracks:
        raise ValueError("A track appears in both reference and query manifests")

    if len(references) != len(groups):
        raise ValueError("Full library does not contain one reference per group")
    if len(references) + len(queries) != len(metadata_rows):
        raise ValueError("Full library does not cover all metadata rows")

    suffix = "full_v1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / ("musicnet_reference_" + suffix + ".csv"), references)
    write_csv(args.output_dir / ("musicnet_query_candidates_" + suffix + ".csv"), queries)

    print("Reference tracks:", len(references))
    print("Query candidates:", len(queries))
    print("Metadata rows:", len(metadata_rows))


if __name__ == "__main__":
    main()
