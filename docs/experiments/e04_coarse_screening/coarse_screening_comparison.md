# Chroma Coarse-Screening Comparison

## 1. Purpose

This experiment measures whether a cheap Chroma summary can reduce the number of DTW comparisons while preserving retrieval quality. Each query is first ranked against reference works with a 24-value Chroma mean/std summary. Ordinary DTW is then run only on the selected candidate works.

The full-library result from the feature-resolution experiment is used as the no-screening baseline. E04 therefore focuses on candidate recall, DTW reduction, and the effect of screening on the final work-level rank.

## 2. Fixed data and method

- 26 same-work query tracks;
- 80 MusicNet reference tracks and 80 reference works;
- 3,332 reference segments;
- CQT-derived Chroma, `hop_length=512`, 12 x 431 per 10-second segment;
- ordinary batched DTW with the Numba backend;
- work-level aggregation after segment matching;
- candidate values: 10, 20, 50, and 100 works;
- the `full` row runs DTW against the complete reference library.

The eight out-of-library queries are retained in the run for operational coverage, but candidate recall is calculated only for the 26 queries whose work exists in the reference library.

## 3. Experiment entry points

```text
scripts/evaluation/e04_coarse_screening/run_experiment.py
scripts/evaluation/e04_coarse_screening/coarse_candidates.py
scripts/evaluation/e04_coarse_screening/evaluate_candidate_k.py
```

`run_experiment.py` runs the end-to-end comparison and reuses the completed full-library baseline. The other two scripts provide the standalone Chroma candidate ranking and candidate-K evaluation.

Example:

```bash
python scripts/evaluation/e04_coarse_screening/run_experiment.py \
  --output-dir results/runs/e4_coarse_screening_v1
```

## 4. Results

| Setting | Candidate recall | DTW reduction | Mean total time/query |
|---|---:|---:|---:|
| Full library | 100.0% | 0.0% | 62.1 s |
| Top 10 works | 80.8% | 84.0% | 9.8 s |
| Top 20 works | 88.5% | 68.6% | 20.0 s |
| Top 50 works | 100.0% | 28.1% | 43.8 s |
| Top 100 works | 100.0% | 0.0% | 63.0 s |

The detailed output is written to `results/runs/e4_coarse_screening_v1/summary.csv` and the accompanying per-query tables. These generated results are ignored experiment artifacts, not source files.

## 5. Interpretation

Top-10 screening saves the most computation but loses some true works before DTW. Top-20 is a middle setting. Top-50 preserved candidate recall for this dataset with a smaller speed gain. The final setting should be selected on a larger, fixed evaluation set; E04 does not establish a universal candidate K or threshold.
