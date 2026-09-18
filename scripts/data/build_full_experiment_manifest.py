"""Build the full MusicNet experiment manifest."""

import argparse
import csv
from pathlib import Path


DEFAULT_REFERENCE = Path("data/manifests/musicnet_reference_full_v1.csv")
DEFAULT_QUERY = Path("data/manifests/musicnet_query_candidates_full_v1.csv")
DEFAULT_OUTPUT = Path("data/manifests/musicnet_full_experiment_v1.csv")

EXTRA_FIELDS = [
    "dataset_version",
    "dataset_role",
    "query_type",
    "reference_track_id",
]


def read_csv(path):
    """Read a UTF-8 CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def build_rows(reference_rows, query_rows):
    """Add experiment roles and return one combined list."""
    if not reference_rows or not query_rows:
        raise ValueError("Both input manifests must contain rows")

    base_fields = list(reference_rows[0].keys())
    if list(query_rows[0].keys()) != base_fields:
        raise ValueError("Reference and query manifests have different columns")

    reference_ids = {row["track_id"] for row in reference_rows}
    query_ids = {row["track_id"] for row in query_rows}
    if len(reference_ids) != len(reference_rows):
        raise ValueError("Reference manifest contains duplicate track_id values")
    if len(query_ids) != len(query_rows):
        raise ValueError("Query manifest contains duplicate track_id values")
    overlap = reference_ids & query_ids
    if overlap:
        raise ValueError("Reference/query track overlap: " + ", ".join(sorted(overlap)))

    reference_by_work = {}
    for row in reference_rows:
        work_id = row["work_id"]
        if work_id in reference_by_work:
            raise ValueError("Reference manifest has more than one track for work_id: " + work_id)
        reference_by_work[work_id] = row["track_id"]

    output_fields = base_fields + EXTRA_FIELDS
    output_rows = []
    for row in reference_rows:
        item = dict(row)
        item.update(
            {
                "dataset_version": "musicnet_full_experiment_v1",
                "dataset_role": "reference_library",
                "query_type": "reference",
                "reference_track_id": row["track_id"],
                "split": "reference",
            }
        )
        output_rows.append(item)

    for row in query_rows:
        reference_track_id = reference_by_work.get(row["work_id"])
        if reference_track_id is None:
            raise ValueError(
                "Query work_id is missing from the reference library: "
                + row["work_id"]
            )
        item = dict(row)
        item.update(
            {
                "dataset_version": "musicnet_full_experiment_v1",
                "dataset_role": "test_query",
                "query_type": "same_work_test",
                "reference_track_id": reference_track_id,
                "split": "test",
            }
        )
        output_rows.append(item)

    return output_fields, output_rows


def write_csv(path, fields, rows):
    """Write a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Combine the full MusicNet reference and query manifests."
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--query", type=Path, default=DEFAULT_QUERY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for path in (args.reference, args.query):
        if not path.is_file():
            raise FileNotFoundError(str(path))

    reference_rows = read_csv(args.reference)
    query_rows = read_csv(args.query)
    fields, rows = build_rows(reference_rows, query_rows)
    write_csv(args.output, fields, rows)

    print("Reference tracks:", len(reference_rows))
    print("Query tracks:", len(query_rows))
    print("Total tracks:", len(rows))
    print("Manifest:", args.output)


if __name__ == "__main__":
    main()
