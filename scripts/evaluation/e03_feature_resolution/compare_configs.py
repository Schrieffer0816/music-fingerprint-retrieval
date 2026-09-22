"""Run the six E3 feature-type and time-resolution comparisons.

The experiment compares CQT-derived Chroma with log-magnitude CQT at
hop lengths 512, 1024, and 2048.  Every configuration uses the same medium
MusicNet manifest, ordinary DTW, and work-level aggregation.  The eight
out-of-library tracks are not included in this same-work retrieval experiment.
"""

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
from numba import get_num_threads, set_num_threads


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.retrieval.run_work_level_retrieval_from_features import (
    group_by_query_track,
    load_feature,
    make_match_row,
    read_csv,
    write_csv,
)
from src.aggregation import aggregate_query_matches
from src.dtw import batched_ordinary_dtw


EXPECTED_FRAMES = {512: 431, 1024: 216, 2048: 108}
CONFIGS = {
    "cqt_chroma_h512": {
        "feature": "chroma",
        "hop_length": 512,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop512_v1"),
    },
    "cqt_chroma_h1024": {
        "feature": "chroma",
        "hop_length": 1024,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop1024_v1"),
    },
    "cqt_chroma_h2048": {
        "feature": "chroma",
        "hop_length": 2048,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop2048_v1"),
    },
    "cqt_db_h512": {
        "feature": "cqt",
        "hop_length": 512,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop512_v1"),
    },
    "cqt_db_h1024": {
        "feature": "cqt",
        "hop_length": 1024,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop1024_v1"),
    },
    "cqt_db_h2048": {
        "feature": "cqt",
        "hop_length": 2048,
        "root": Path("data/features/musicnet_e14_medium_cqt_hop2048_v1"),
    },
}


def find_index(root):
    """Find the one feature index in a feature directory."""
    paths = list(root.glob("*features_v1.csv"))
    if len(paths) != 1:
        raise ValueError("Expected one feature index in " + str(root))
    return paths[0]


def validate_index(rows, config):
    """Validate metadata and dimensions for one E3 configuration."""
    if not rows:
        raise ValueError("Feature index is empty")
    hop = str(config["hop_length"])
    frames = str(EXPECTED_FRAMES[config["hop_length"]])
    required = {
        "segment_id", "track_id", "work_id", "split", "dataset_role",
        "feature_relpath", "hop_length", "chroma_bins", "chroma_frames",
        "cqt_bins", "cqt_frames",
    }
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError("Feature index is missing: " + ", ".join(missing))
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate segment IDs in " + config["name"])
    for row in rows:
        if row["hop_length"] != hop:
            raise ValueError("Unexpected hop length in " + config["name"])
        if row["cqt_bins"] != "96" or row["cqt_frames"] != frames:
            raise ValueError("Unexpected CQT dimensions in " + config["name"])
        if row["chroma_bins"] != "12" or row["chroma_frames"] != frames:
            raise ValueError("Unexpected Chroma dimensions in " + config["name"])
    return rows


def load_configs(selected):
    """Load and validate all selected configuration indexes."""
    loaded = {}
    base_rows = None
    base_fields = [
        "segment_id", "track_id", "work_id", "dataset_role", "split",
        "start_seconds", "end_seconds", "sample_rate", "num_samples",
    ]
    for name in selected:
        config = dict(CONFIGS[name])
        config["name"] = name
        root = config["root"]
        if not root.is_dir():
            raise FileNotFoundError(str(root))
        rows = validate_index(read_csv(find_index(root)), config)
        comparable = [[row[field] for field in base_fields] for row in rows]
        if base_rows is None:
            base_rows = comparable
        elif comparable != base_rows:
            raise ValueError("Indexes do not describe the same segments: " + name)
        config["rows"] = rows
        loaded[name] = config
    return loaded


def feature_storage_bytes(root):
    """Return the size of cached feature arrays, excluding the CSV index."""
    return sum(path.stat().st_size for path in (root / "segments").glob("*.npz"))


def load_reference_batches(config, reference_rows, batch_size):
    """Load reference features in bounded DTW batches."""
    batches = []
    for start in range(0, len(reference_rows), batch_size):
        batch_rows = reference_rows[start:start + batch_size]
        features = np.stack([
            load_feature(row, config["root"], config["feature"])
            for row in batch_rows
        ])
        batches.append((batch_rows, features))
    return batches


def match_track(config, query_rows, batches, reference_track_count):
    """Match one complete query track and aggregate to work level."""
    evidence = []
    started = time.perf_counter()
    for query in query_rows:
        feature = load_feature(query, config["root"], config["feature"])
        best = {}
        for reference_rows, reference_features in batches:
            results = batched_ordinary_dtw(
                feature, reference_features, backend="numba"
            )
            for reference, result in zip(reference_rows, results):
                key = reference["track_id"]
                candidate = (result["dtw_score"], reference["segment_id"])
                if key not in best or candidate < best[key][0]:
                    best[key] = (candidate, make_match_row(
                        query, reference, result, config["feature"]
                    ))
        evidence.extend(item[1] for item in best.values())
    ranked = aggregate_query_matches(evidence, top_k=reference_track_count)
    elapsed = time.perf_counter() - started
    for row in ranked:
        row["query_elapsed_seconds"] = f"{elapsed:.6f}"
    return ranked, elapsed


def save_table(path, rows):
    """Write a small UTF-8 CSV table."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_config_names(value):
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise ValueError("Unknown configuration: " + ", ".join(unknown))
    if not names:
        raise ValueError("configs must contain at least one configuration")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/runs/e3_feature_resolution_v1"),
    )
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-query-tracks", type=int)
    parser.add_argument("--max-segments-per-query", type=int)
    args = parser.parse_args()
    for value in (args.threads, args.batch_size, args.max_query_tracks,
                  args.max_segments_per_query):
        if value is not None and value <= 0:
            raise ValueError("Limits, threads and batch size must be positive")
    selected = parse_config_names(args.configs)
    configs = load_configs(selected)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Use a new or empty output directory to avoid mixing runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_num_threads(args.threads)

    first_rows = next(iter(configs.values()))["rows"]
    reference_rows = [row for row in first_rows
                      if row["dataset_role"] == "reference_library"]
    query_rows = [row for row in first_rows
                  if row["dataset_role"] == "evaluation_query"]
    groups = list(group_by_query_track(query_rows).values())
    if args.max_query_tracks:
        groups = groups[:args.max_query_tracks]
    reference_tracks = {row["track_id"] for row in reference_rows}
    reference_works = {row["work_id"] for row in reference_rows}
    if len(reference_tracks) != 80 or len(reference_works) != 80 or not groups:
        raise ValueError("Expected 80 reference works and nonempty queries")
    if any(row["work_id"] not in reference_works
           or row["track_id"] in reference_tracks
           for group in groups for row in group):
        raise ValueError("Invalid same-work query or reference/query overlap")

    summaries = []
    details = []
    for name in selected:
        config = configs[name]
        config_groups = [group[:] for group in groups]
        if args.max_segments_per_query:
            config_groups = [group[:args.max_segments_per_query]
                             for group in config_groups]
        load_start = time.perf_counter()
        batches = load_reference_batches(config, reference_rows, args.batch_size)
        reference_load_seconds = time.perf_counter() - load_start
        warm = load_feature(config_groups[0][0], config["root"], config["feature"])
        batched_ordinary_dtw(warm, batches[0][1], backend="numba")
        config_dir = args.output_dir / name
        config_dir.mkdir(parents=True, exist_ok=True)
        config_details = []
        print(name, "reference segments:", len(reference_rows),
              "threads:", get_num_threads(), flush=True)
        for index, group in enumerate(config_groups, 1):
            ranked, elapsed = match_track(
                config, group, batches, len(reference_tracks)
            )
            correct = next(row["rank"] for row in ranked
                           if row["reference_work_id"] == group[0]["work_id"])
            write_csv(config_dir / (group[0]["track_id"] + ".csv"), ranked)
            row = dict(
                config=name, feature_type=config["feature"],
                hop_length=config["hop_length"],
                query_track_id=group[0]["track_id"],
                query_work_id=group[0]["work_id"],
                query_segments=len(group), correct_rank=correct,
                top1_work_id=ranked[0]["reference_work_id"],
                query_seconds=round(elapsed, 6),
            )
            details.append(row)
            config_details.append(row)
            save_table(args.output_dir / "queries.csv", details)
            print(name, index, "/", len(config_groups), group[0]["track_id"],
                  "rank:", correct, "seconds:", round(elapsed, 2), flush=True)
        summaries.append(dict(
            config=name, feature_type=config["feature"],
            hop_length=config["hop_length"], query_count=len(config_details),
            reference_tracks=len(reference_tracks),
            reference_segments=len(reference_rows),
            reference_load_seconds=round(reference_load_seconds, 6),
            feature_storage_bytes=feature_storage_bytes(config["root"]),
            threads=get_num_threads(), batch_size=args.batch_size,
            limited_run=bool(args.max_query_tracks or args.max_segments_per_query),
            top1=sum(row["correct_rank"] == 1 for row in config_details)
            / len(config_details),
            recall_at_5=sum(row["correct_rank"] <= 5 for row in config_details)
            / len(config_details),
            recall_at_10=sum(row["correct_rank"] <= 10 for row in config_details)
            / len(config_details),
            mrr=sum(1 / row["correct_rank"] for row in config_details)
            / len(config_details),
            mean_query_seconds=sum(row["query_seconds"] for row in config_details)
            / len(config_details),
        ))
        save_table(args.output_dir / "summary.csv", summaries)
        del batches
        gc.collect()
    print("Completed:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
