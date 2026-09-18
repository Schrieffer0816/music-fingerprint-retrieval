"""Step 2: build the first frozen dataset from candidate manifests.

The input files are the full candidate manifests created by
``select_musicnet_library.py``. This script selects the quick-test records,
assigns their roles and checks for leakage. It does not copy or decode audio.
"""

import argparse
import csv
from pathlib import Path


# These are the 20 reference tracks selected for the first quick experiment.
# The IDs are reviewed choices, not the result of tuning a retrieval score.
SMALL_REFERENCE_IDS = [
    "2343", "2322", "2359", "2389", "2471", "2486", "2510", "2611",
    "1788", "1918", "2335", "1733", "2194", "2186", "2217", "2202",
    "2075", "2112", "2166", "2177",
]

# Keep alternate recordings of one work in one query split.
QUERY_SPLITS = {
    "development": ["1792", "2325", "2364", "2392"],
    "validation": ["1922", "2476", "2490", "2514"],
    "test": ["2341", "2346", "2350", "2614"],
}

# These works are absent from the 20-track reference library.
OOD_MUSICNET_IDS = ["1771", "1817", "2104", "2127", "2241"]
DATASET_VERSION = "musicnet_small_frozen_v1"


def read_csv(path):
    """Read a UTF-8 CSV file and return a list of dictionaries."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    """Write a list of dictionaries to a UTF-8 CSV file."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_frozen_fields(
    old_row,
    dataset_role,
    split,
    query_type,
    reference_track_id,
):
    """Copy a candidate row and add fields used by the frozen dataset."""
    row = dict(old_row)
    # These explanatory fields are not part of the generated manifest schema.
    # Remove them as well when an older full CSV is used as input.
    removable_fields = [
        "selection_reason",
        "recording_identity_status",
        "notes",
        "role",
        "metadata_seconds",
        "audio_bytes",
        "original_dataset_split",
        "audio_check",
        "performer",
        "performer_status",
        "freeze_status",
        "is_reference_library",
    ]
    for field in removable_fields:
        row.pop(field, None)
    row["dataset_version"] = DATASET_VERSION
    row["dataset_role"] = dataset_role
    row["split"] = split
    row["query_type"] = query_type
    row["reference_track_id"] = reference_track_id
    return row


def add_count(counts, name):
    """Increase a simple dictionary counter."""
    if name not in counts:
        counts[name] = 0
    counts[name] += 1


def build_manifest(reference_path, query_path):
    """Select and validate the first frozen dataset."""
    full_references = read_csv(reference_path)
    full_queries = read_csv(query_path)

    references_by_id = {}
    for row in full_references:
        musicnet_id = row["musicnet_id"]
        if musicnet_id in references_by_id:
            raise ValueError("Duplicate reference ID: " + musicnet_id)
        references_by_id[musicnet_id] = row

    queries_by_id = {}
    for row in full_queries:
        musicnet_id = row["musicnet_id"]
        if musicnet_id in queries_by_id:
            raise ValueError("Duplicate query ID: " + musicnet_id)
        queries_by_id[musicnet_id] = row

    for musicnet_id in SMALL_REFERENCE_IDS:
        if musicnet_id not in references_by_id:
            raise ValueError("Small reference ID is missing: " + musicnet_id)

    selected_query_ids = []
    for split in QUERY_SPLITS:
        for musicnet_id in QUERY_SPLITS[split]:
            selected_query_ids.append(musicnet_id)
            if musicnet_id not in queries_by_id:
                raise ValueError("Query ID is missing: " + musicnet_id)
    if len(selected_query_ids) != len(set(selected_query_ids)):
        raise ValueError("A query ID appears in more than one split")

    # Check that all alternate recordings of one work stay together.
    work_splits = {}
    for split in QUERY_SPLITS:
        for musicnet_id in QUERY_SPLITS[split]:
            work_id = queries_by_id[musicnet_id]["work_id"]
            if work_id not in work_splits:
                work_splits[work_id] = set()
            work_splits[work_id].add(split)
    for work_id in work_splits:
        if len(work_splits[work_id]) > 1:
            raise ValueError("One work appears in more than one query split: " + work_id)

    reference_by_work = {}
    frozen_rows = []
    for musicnet_id in SMALL_REFERENCE_IDS:
        row = references_by_id[musicnet_id]
        work_id = row["work_id"]
        if work_id in reference_by_work:
            raise ValueError("More than one small reference for work: " + work_id)
        reference_by_work[work_id] = row
        frozen_rows.append(
            add_frozen_fields(
                row,
                "reference_library",
                "reference",
                "reference",
                row["track_id"],
            )
        )

    for split in QUERY_SPLITS:
        ids = sorted(QUERY_SPLITS[split], key=int)
        for musicnet_id in ids:
            row = queries_by_id[musicnet_id]
            reference = reference_by_work.get(row["work_id"])
            if reference is None:
                raise ValueError("Query has no matching small reference work: " + musicnet_id)
            frozen_rows.append(
                add_frozen_fields(
                    row,
                    split + "_query",
                    split,
                    "same_work_alternate",
                    reference["track_id"],
                )
            )

    for musicnet_id in OOD_MUSICNET_IDS:
        if musicnet_id not in references_by_id:
            raise ValueError("OOD ID is missing from the full reference list: " + musicnet_id)
        row = references_by_id[musicnet_id]
        if row["work_id"] in reference_by_work:
            raise ValueError("OOD work is already in the small reference library: " + musicnet_id)
        frozen_rows.append(
            add_frozen_fields(
                row,
                "out_of_library_query",
                "ood_test",
                "out_of_library",
                "",
            )
        )

    reference_tracks = set()
    all_tracks = set()
    for row in frozen_rows:
        track_id = row["track_id"]
        if track_id in all_tracks:
            raise ValueError("Duplicate track ID in frozen list: " + track_id)
        all_tracks.add(track_id)
        if row["dataset_role"] == "reference_library":
            reference_tracks.add(track_id)
    for row in frozen_rows:
        if row["dataset_role"] != "reference_library" and row["track_id"] in reference_tracks:
            raise ValueError("Query track is also in the reference library")

    role_counts = {}
    for row in frozen_rows:
        add_count(role_counts, row["dataset_role"])
    print("Reference tracks:", role_counts["reference_library"])
    print("Development queries:", role_counts["development_query"])
    print("Validation queries:", role_counts["validation_query"])
    print("Test queries:", role_counts["test_query"])
    print("Out-of-library queries:", role_counts["out_of_library_query"])
    return frozen_rows


def main():
    parser = argparse.ArgumentParser(description="Build the small frozen dataset.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    args = parser.parse_args()

    reference_path = args.manifest_dir / "musicnet_reference_full_v1.csv"
    query_path = args.manifest_dir / "musicnet_query_candidates_full_v1.csv"
    output_path = args.manifest_dir / "musicnet_small_frozen_v1.csv"

    for path in [reference_path, query_path]:
        if not path.is_file():
            raise FileNotFoundError(str(path))

    rows = build_manifest(reference_path, query_path)
    write_csv(output_path, rows)
    print("Frozen manifest:", output_path)


if __name__ == "__main__":
    main()
