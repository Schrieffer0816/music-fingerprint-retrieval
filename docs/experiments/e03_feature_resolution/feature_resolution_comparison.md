# Feature Type and Time Resolution Comparison

## 1. Purpose

This experiment studies two choices in the music retrieval pipeline:

1. the feature type used by DTW;
2. the time resolution of the feature sequence.

It compares CQT-derived Chroma with log-magnitude CQT at three hop lengths: 512, 1024, and 2048 samples.

## 2. Data and fixed settings

All six configurations use the same data and retrieval protocol:

- 26 same-work test queries;
- 80 reference tracks and 80 reference works;
- 3332 reference segments;
- 10-second segments with the same segment boundaries;
- ordinary batched DTW with the Numba backend;
- work-level result aggregation;
- no Chroma coarse screening.

The eight out-of-library tracks are not included in this same-work comparison.

At a sample rate of 22050 Hz, the three hop lengths correspond to about 23.2 ms, 46.4 ms, and 92.9 ms between adjacent frames. The expected feature lengths for one 10-second segment are 431, 216, and 108 frames.

## 3. Compared configurations

| Configuration | Feature sequence | Hop length | Dimensions per 10-second segment |
|---|---|---:|---:|
| `cqt_chroma_h512` | CQT-derived Chroma | 512 | 12 × 431 |
| `cqt_chroma_h1024` | CQT-derived Chroma | 1024 | 12 × 216 |
| `cqt_chroma_h2048` | CQT-derived Chroma | 2048 | 12 × 108 |
| `cqt_db_h512` | Log-magnitude CQT | 512 | 96 × 431 |
| `cqt_db_h1024` | Log-magnitude CQT | 1024 | 96 × 216 |
| `cqt_db_h2048` | Log-magnitude CQT | 2048 | 96 × 108 |

The feature arrays are generated before retrieval. The experiment script checks that all six indexes describe the same segments and that their dimensions match the selected hop length.

## 4. Experiment entry point

```text
scripts/evaluation/e03_feature_resolution/compare_configs.py
```

Run all six configurations with:

```bash
python scripts/evaluation/e03_feature_resolution/compare_configs.py \
  --output-dir results/runs/e3_feature_resolution_v1
```

The script loads the cached features, matches every query track against the reference tracks with ordinary DTW, aggregates segment evidence to the work level, and writes the summary tables.

## 5. Results

| Configuration | Top-1 | Recall@5 | Recall@10 | MRR | Mean query time |
|---|---:|---:|---:|---:|---:|
| Chroma, hop 512 | 76.9% | 80.8% | 84.6% | 78.9% | 62.1 s |
| Chroma, hop 1024 | 76.9% | 80.8% | 80.8% | 78.8% | 16.5 s |
| Chroma, hop 2048 | 73.1% | 80.8% | 88.5% | 77.1% | 4.8 s |
| Log-magnitude CQT, hop 512 | 65.4% | 69.2% | 84.6% | 69.1% | 325.5 s |
| Log-magnitude CQT, hop 1024 | 69.2% | 76.9% | 84.6% | 72.9% | 86.1 s |
| Log-magnitude CQT, hop 2048 | 61.5% | 73.1% | 84.6% | 68.7% | 22.7 s |

The recorded output is stored under:

```text
results/runs/e3_feature_resolution_v1/
```

This directory contains `summary.csv`, `queries.csv`, and one result file for each configuration. It is an ignored experiment-output directory and is not part of the source distribution.

## 6. Interpretation

On this dataset, Chroma is much faster than log-magnitude CQT and gives better Top-1 and MRR results. Increasing the hop length reduces the number of frames and therefore greatly reduces DTW time.

For Chroma, hop 1024 keeps the same Top-1 result as hop 512 with much lower cost. Hop 2048 is the fastest and has the highest Recall@10 in this comparison, but its Top-1 result is lower. These results show a speed–resolution trade-off; they do not prove that one setting is best for every dataset or query type.
