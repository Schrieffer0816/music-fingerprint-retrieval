"""Build a medium MusicNet manifest for the E1-E4 comparisons.

The comparison experiments do not tune parameters, so they use one fixed
reference library and one fixed evaluation-query set.  This script keeps all
MusicNet alternate recordings that have a matching reference work, then
fills the reference library to a deterministic medium size using a balanced
round-robin over composer and ensemble groups.  A small optional set of
works outside the library is also included for out-of-library checks.

The script reads the candidate manifests made from the original MusicNet
metadata.  It does not copy or decode audio files.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


DATASET_VERSION = "musicnet_e14_medium_v1"
REFERENCE_COUNT = 80
OOD_COUNT = 8

DEFAULT_REFERENCE = Path("data/manifests/musicnet_reference_full_v1.csv")
DEFAULT_QUERY = Path("data/manifests/musicnet_query_candidates_full_v1.csv")
DEFAULT_OUTPUT = Path("data/manifests/musicnet_e14_medium_v1.csv")

EXTRA_FIELDS = [
    "dataset_version",
    "dataset_role",
    "query_type",
    "reference_track_id",
]


def read_csv(path):
    """Read a UTF-8 CSV file and return dictionaries."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def numeric_id(row):
    """Return a numeric MusicNet ID for deterministic ordering."""
    return int(row["musicnet_id"])


def validate_candidates(reference_rows, query_rows):
    """Check the basic invariants of the two candidate manifests."""
    if not reference_rows or not query_rows:
        raise ValueError("Both candidate manifests must contain rows")

    reference_ids = {row["track_id"] for row in reference_rows}
    query_ids = {row["track_id"] for row in query_rows}
    if len(reference_ids) != len(reference_rows):
        raise ValueError("Reference candidates contain duplicate track_id values")
    if len(query_ids) != len(query_rows):
        raise ValueError("Query candidates contain duplicate track_id values")
    overlap = reference_ids & query_ids
    if overlap:
        raise ValueError("Reference/query candidate overlap: " + ", ".join(sorted(overlap)))

    reference_work_ids = [row["work_id"] for row in reference_rows]
    if len(reference_work_ids) != len(set(reference_work_ids)):
        raise ValueError("Reference candidates must contain one row per work_id")

    reference_by_work = {row["work_id"]: row for row in reference_rows}
    missing = [row["track_id"] for row in query_rows if row["work_id"] not in reference_by_work]
    if missing:
        raise ValueError("Query candidates without a reference work: " + ", ".join(missing))


def group_key(row):
    """Return the balancing group used when filling the reference library."""
    return (row["composer"].strip().lower(), row["ensemble"].strip().lower())


def round_robin_rows(rows, count, excluded_work_ids=None):
    """Select rows by cycling through sorted composer/ensemble groups."""
    excluded_work_ids = excluded_work_ids or set()
    buckets = defaultdict(list)
    for row in rows:
        if row["work_id"] not in excluded_work_ids:
            buckets[group_key(row)].append(row)

    for bucket_rows in buckets.values():
        bucket_rows.sort(key=numeric_id)

    selected = []
    bucket_keys = sorted(buckets)
    while len(selected) < count:
        added_this_round = False
        for key in bucket_keys:
            bucket = buckets[key]
            if not bucket:
                continue
            selected.append(bucket.pop(0))
            added_this_round = True
            if len(selected) == count:
                break
        if not added_this_round:
            break

    if len(selected) != count:
        raise ValueError("Not enough candidate rows to select " + str(count))
    return selected


def add_role(row, dataset_role, query_type, reference_track_id, split):
    """Copy a candidate row and add the fixed-comparison role fields."""
    result = dict(row)
    result["dataset_version"] = DATASET_VERSION
    result["dataset_role"] = dataset_role
    result["query_type"] = query_type
    result["reference_track_id"] = reference_track_id
    result["split"] = split
    return result


def build_rows(reference_rows, query_rows, reference_count=REFERENCE_COUNT, ood_count=OOD_COUNT):
    """Build and validate the medium fixed-comparison manifest."""
    validate_candidates(reference_rows, query_rows)
    reference_by_work = {row["work_id"]: row for row in reference_rows}

    query_work_ids = {row["work_id"] for row in query_rows}
    matched_references = [
        reference_by_work[work_id]
        for work_id in sorted(query_work_ids)
    ]
    if len(matched_references) > reference_count:
        raise ValueError("reference_count is smaller than the matched query works")

    extra_references = round_robin_rows(
        reference_rows,
        reference_count - len(matched_references),
        excluded_work_ids=query_work_ids,
    )
    selected_references = sorted(
        matched_references + extra_references,
        key=numeric_id,
    )
    selected_work_ids = {row["work_id"] for row in selected_references}
    reference_by_selected_work = {row["work_id"]: row for row in selected_references}

    selected_queries = []
    for row in sorted(query_rows, key=numeric_id):
        reference = reference_by_selected_work.get(row["work_id"])
        if reference is None:
            raise ValueError("Query work is missing from selected library: " + row["track_id"])
        selected_queries.append(
            add_role(
                row,
                "evaluation_query",
                "same_work_evaluation",
                reference["track_id"],
                "evaluation",
            )
        )

    ood_candidates = [
        row for row in reference_rows if row["work_id"] not in selected_work_ids
    ]
    selected_ood = round_robin_rows(ood_candidates, ood_count)

    output_rows = []
    for row in selected_references:
        output_rows.append(
            add_role(
                row,
                "reference_library",
                "reference",
                row["track_id"],
                "reference",
            )
        )
    output_rows.extend(selected_queries)
    for row in selected_ood:
        output_rows.append(
            add_role(
                row,
                "out_of_library_query",
                "out_of_library",
                "",
                "evaluation",
            )
        )

    track_ids = [row["track_id"] for row in output_rows]
    if len(track_ids) != len(set(track_ids)):
        raise ValueError("The output contains duplicate track_id values")
    reference_tracks = {
        row["track_id"]
        for row in output_rows
        if row["dataset_role"] == "reference_library"
    }
    if any(row["track_id"] in reference_tracks for row in output_rows if row["dataset_role"] != "reference_library"):
        raise ValueError("A query track also appears in the reference library")

    return output_rows


def write_csv(path, rows):
    """Write the manifest as UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Build the medium fixed-comparison manifest for E1-E4."
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--query", type=Path, default=DEFAULT_QUERY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-count", type=int, default=REFERENCE_COUNT)
    parser.add_argument("--ood-count", type=int, default=OOD_COUNT)
    args = parser.parse_args()

    if args.reference_count <= 0 or args.ood_count < 0:
        raise ValueError("reference-count must be positive and ood-count cannot be negative")
    for path in (args.reference, args.query):
        if not path.is_file():
            raise FileNotFoundError(str(path))

    rows = build_rows(
        read_csv(args.reference),
        read_csv(args.query),
        reference_count=args.reference_count,
        ood_count=args.ood_count,
    )
    write_csv(args.output, rows)

    counts = defaultdict(int)
    for row in rows:
        counts[row["dataset_role"]] += 1
    print("Reference tracks:", counts["reference_library"])
    print("Evaluation queries:", counts["evaluation_query"])
    print("Out-of-library queries:", counts["out_of_library_query"])
    print("Total tracks:", len(rows))
    print("Manifest:", args.output)


if __name__ == "__main__":
    main()
