"""Compare cached CQT-Chroma and STFT-Chroma with the same DTW pipeline."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from numba import get_num_threads, set_num_threads

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.retrieval.run_work_level_retrieval_from_features import (
    read_csv, load_feature, group_by_query_track, make_match_row, write_csv,
)
from src.aggregation import aggregate_query_matches
from src.dtw import batched_ordinary_dtw


def load_indexes():
    roots = {
        'cqt': Path('data/features/musicnet_e14_medium_cqt_hop512_v1'),
        'stft': Path('data/features/musicnet_e14_medium_stft_chroma_hop512_v1'),
    }
    indexes = {}
    for name, root in roots.items():
        paths = list(root.glob('*features_v1.csv'))
        if len(paths) != 1:
            raise ValueError('Expected one feature index in ' + str(root))
        indexes[name] = read_csv(paths[0])
    fields = ['segment_id', 'track_id', 'work_id', 'dataset_role', 'split',
              'start_seconds', 'end_seconds', 'sample_rate', 'num_samples',
              'hop_length', 'chroma_bins', 'chroma_frames']
    for name, rows in indexes.items():
        if len({r['segment_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate segment IDs: ' + name)
        if any(r['hop_length'] != '512' or r['chroma_bins'] != '12'
               or r['chroma_frames'] != '431' for r in rows):
            raise ValueError('Expected hop512, 12 bins and 431 frames')
    if [[r[f] for f in fields] for r in indexes['cqt']] != [
            [r[f] for f in fields] for r in indexes['stft']]:
        raise ValueError('The two indexes do not describe the same segments')
    return roots, indexes


def match_track(query_rows, root, references, batches):
    """Keep each segment's best match per reference track before aggregation."""
    evidence = []
    started = time.perf_counter()
    for query in query_rows:
        feature = load_feature(query, root, 'chroma')
        best = {}
        for batch_rows, batch_features in batches:
            results = batched_ordinary_dtw(feature, batch_features, backend='numba')
            for reference, result in zip(batch_rows, results):
                key = reference['track_id']
                candidate = (result['dtw_score'], reference['segment_id'])
                if key not in best or candidate < best[key][0]:
                    best[key] = (candidate, make_match_row(
                        query, reference, result, 'chroma'))
        evidence.extend(item[1] for item in best.values())
    ranked = aggregate_query_matches(evidence, top_k=len(references))
    elapsed = time.perf_counter() - started
    for row in ranked:
        row['query_elapsed_seconds'] = f'{elapsed:.6f}'
    return ranked, elapsed


def save_table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path('results/runs/chroma_source_comparison_v1'))
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-query-tracks', type=int)
    parser.add_argument('--max-segments-per-query', type=int)
    args = parser.parse_args()
    for value in (args.threads, args.batch_size, args.max_query_tracks,
                  args.max_segments_per_query):
        if value is not None and value <= 0:
            raise ValueError('Limits, threads and batch size must be positive')
    roots, indexes = load_indexes()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Use a new or empty output directory to avoid mixing runs')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_num_threads(args.threads)
    summary = []
    details = []
    for name in ('cqt', 'stft'):
        rows = indexes[name]
        reference_rows = [r for r in rows if r['dataset_role'] == 'reference_library']
        query_rows = [r for r in rows if r['dataset_role'] == 'evaluation_query']
        groups = list(group_by_query_track(query_rows).values())
        if args.max_query_tracks:
            groups = groups[:args.max_query_tracks]
        references = {r['track_id'] for r in reference_rows}
        work_ids = {r['work_id'] for r in reference_rows}
        if len(references) != 80 or len(work_ids) != 80 or not groups:
            raise ValueError('Expected 80 reference works and nonempty queries')
        if any(r['work_id'] not in work_ids or r['track_id'] in references
               for group in groups for r in group):
            raise ValueError('Invalid same-work query or reference/query overlap')
        load_start = time.perf_counter()
        batches = []
        for start in range(0, len(reference_rows), args.batch_size):
            batch_rows = reference_rows[start:start + args.batch_size]
            features = np.stack([load_feature(r, roots[name], 'chroma')
                                 for r in batch_rows])
            batches.append((batch_rows, features))
        load_seconds = time.perf_counter() - load_start
        warm = load_feature(groups[0][0], roots[name], 'chroma')
        batched_ordinary_dtw(warm, batches[0][1], backend='numba')
        print(name, 'reference segments:', len(reference_rows),
              'threads:', get_num_threads(), flush=True)
        config_details = []
        for index, group in enumerate(groups, 1):
            if args.max_segments_per_query:
                group = group[:args.max_segments_per_query]
            ranked, elapsed = match_track(group, roots[name], references, batches)
            correct = next(r['rank'] for r in ranked
                           if r['reference_work_id'] == group[0]['work_id'])
            write_csv(args.output_dir / (name + '_' + group[0]['track_id'] + '.csv'),
                      ranked)
            row = dict(source=name, query_track_id=group[0]['track_id'],
                       query_work_id=group[0]['work_id'], query_segments=len(group),
                       correct_rank=correct, top1_work_id=ranked[0]['reference_work_id'],
                       query_seconds=round(elapsed, 6))
            details.append(row)
            config_details.append(row)
            save_table(args.output_dir / 'queries.csv', details)
            print(name, index, '/', len(groups), group[0]['track_id'],
                  'rank:', correct, 'seconds:', round(elapsed, 2), flush=True)
        summary.append(dict(
            source=name, query_count=len(config_details), reference_tracks=80,
            reference_segments=len(reference_rows), hop_length=512,
            threads=get_num_threads(), batch_size=args.batch_size,
            limited_run=bool(args.max_query_tracks or args.max_segments_per_query),
            top1=sum(r['correct_rank'] == 1 for r in config_details)/len(config_details),
            recall_at_5=sum(r['correct_rank'] <= 5 for r in config_details)/len(config_details),
            recall_at_10=sum(r['correct_rank'] <= 10 for r in config_details)/len(config_details),
            mrr=sum(1/r['correct_rank'] for r in config_details)/len(config_details),
            mean_query_seconds=sum(r['query_seconds'] for r in config_details)/len(config_details),
            reference_load_seconds=load_seconds,
        ))
        save_table(args.output_dir / 'summary.csv', summary)
        del batches
    print('Completed:', args.output_dir, flush=True)


if __name__ == '__main__':
    main()
