"""Run every provisional validation clip against the full MusicNet library.

This is an exploratory run. It does not choose or lock a threshold, and it
never reads the independent test manifest.
"""

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.retrieval.run_work_level_retrieval_from_audio import (
    check_index_rows,
    load_feature,
    read_csv,
    retrieve_audio_query,
)


DEFAULT_MANIFEST = Path("data/manifests/threshold_validation_provisional_v1.csv")
DEFAULT_INDEX = Path(
    "data/features/musicnet_reference_full_cqt_hop512_v1/"
    "musicnet_reference_full_features_v1.csv"
)
DEFAULT_FEATURE_ROOT = Path("data/features/musicnet_reference_full_cqt_hop512_v1")
DEFAULT_OUTPUT = Path(
    "results/runs/threshold_validation_exhaustive_provisional_v1.csv"
)

OUTPUT_FIELDS = [
    "query_id", "label", "source_dataset", "instrument", "target_work_id",
    "top1_work_id", "top1_score", "top5_work_ids", "target_rank",
    "target_score", "top1_correct", "query_elapsed_seconds",
    "wall_seconds", "reference_work_count", "reference_segment_count",
    "status", "error_message",
]


def audio_sha256(path):
    """Hash a query clip without loading it into memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_queries(manifest, query_ids):
    rows = read_csv(manifest)
    if not rows:
        raise ValueError("Validation manifest is empty")
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("Manifest contains a non-validation query")
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Manifest has duplicate query IDs")
    if query_ids:
        unknown = set(query_ids) - {row["query_id"] for row in rows}
        if unknown:
            raise ValueError("Unknown query IDs: " + ", ".join(sorted(unknown)))
        rows = [row for row in rows if row["query_id"] in query_ids]
    return rows


def make_result(query, rankings, wall_seconds, reference_work_count, segment_count):
    first = rankings[0]
    target = next(
        (row for row in rankings if row["reference_work_id"] == query["target_work_id"]),
        None,
    )
    positive = query["label"] == "in_library"
    if positive and target is None:
        raise ValueError("Target work is absent from the complete ranking")
    return {
        "query_id": query["query_id"],
        "label": query["label"],
        "source_dataset": query["source_dataset"],
        "instrument": query["instrument"],
        "target_work_id": query["target_work_id"],
        "top1_work_id": first["reference_work_id"],
        "top1_score": f'{float(first["aggregate_dtw_score"]):.6f}',
        "top5_work_ids": ";".join(row["reference_work_id"] for row in rankings[:5]),
        "target_rank": target["rank"] if target else "",
        "target_score": f'{float(target["aggregate_dtw_score"]):.6f}' if target else "",
        "top1_correct": int(first["reference_work_id"] == query["target_work_id"])
        if positive else "",
        "query_elapsed_seconds": first["query_elapsed_seconds"],
        "wall_seconds": f"{wall_seconds:.3f}",
        "reference_work_count": reference_work_count,
        "reference_segment_count": segment_count,
        "status": "success",
        "error_message": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--feature-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-ids", nargs="*")
    parser.add_argument("--reference-batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    queries = select_queries(args.manifest, args.query_ids)
    index_rows = read_csv(args.feature_index)
    check_index_rows(index_rows)
    reference_rows = [row for row in index_rows if row["split"] == "reference"]
    reference_work_count = len({row["work_id"] for row in reference_rows})
    if args.reference_batch_size <= 0:
        raise ValueError("Reference batch size must be positive")

    completed = set()
    if args.resume and args.output.exists():
        old_rows = read_csv(args.output)
        if old_rows and list(old_rows[0]) != OUTPUT_FIELDS:
            raise ValueError("Existing output has different columns")
        completed = {row["query_id"] for row in old_rows}
    elif args.output.exists():
        raise FileExistsError(str(args.output) + " (use --resume to continue)")

    pending = [query for query in queries if query["query_id"] not in completed]
    for query in pending:
        audio_path = PROJECT_ROOT / query["query_audio_relpath"]
        if not audio_path.is_file():
            raise FileNotFoundError(str(audio_path))
        if audio_sha256(audio_path) != query["query_audio_sha256"]:
            raise ValueError("Query audio hash changed: " + query["query_id"])

    print(
        f"Validation queries: {len(queries)}; pending: {len(pending)}; "
        f"reference works: {reference_work_count}; segments: {len(reference_rows)}",
        flush=True,
    )
    print("Loading reference Chroma once...", flush=True)
    reference_features = {
        row["segment_id"]: load_feature(row, args.feature_root, "chroma")
        for row in reference_rows
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume and args.output.exists() else "x",
                          encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
            file.flush()
        for index, query in enumerate(pending, start=1):
            started = time.perf_counter()
            try:
                rankings = retrieve_audio_query(
                    PROJECT_ROOT / query["query_audio_relpath"],
                    index_rows,
                    args.feature_root,
                    "chroma",
                    top_k=reference_work_count,
                    coarse_top_k=0,
                    reference_batch_size=args.reference_batch_size,
                    cached_reference_features=reference_features,
                )
                result = make_result(
                    query, rankings, time.perf_counter() - started,
                    reference_work_count, len(reference_rows),
                )
            except Exception as error:
                result = {field: "" for field in OUTPUT_FIELDS}
                result.update({
                    "query_id": query["query_id"], "label": query["label"],
                    "source_dataset": query["source_dataset"],
                    "instrument": query["instrument"],
                    "target_work_id": query["target_work_id"],
                    "wall_seconds": f"{time.perf_counter() - started:.3f}",
                    "reference_work_count": reference_work_count,
                    "reference_segment_count": len(reference_rows),
                    "status": "error",
                    "error_message": type(error).__name__ + ": " + str(error),
                })
            writer.writerow(result)
            file.flush()
            print(
                f'{len(completed) + index}/{len(queries)} {query["query_id"]} '
                f'{result["status"]} top1={result["top1_work_id"]} '
                f'target_rank={result["target_rank"]} '
                f'wall={result["wall_seconds"]}s',
                flush=True,
            )

    print("Output:", args.output, flush=True)


if __name__ == "__main__":
    main()
