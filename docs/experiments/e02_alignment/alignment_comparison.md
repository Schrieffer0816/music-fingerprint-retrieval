# Alignment method comparison

This experiment compares two ways to compare two Chroma sequences:

1. frame-wise mean cosine distance;
2. ordinary dynamic time warping (DTW).

The feature representation and the work-level aggregation rule stay the same.
Only the alignment method changes.

## Fixed data and features

The experiment uses the medium MusicNet comparison set:

- 80 reference tracks from 80 works;
- 3,332 reference segments;
- 26 same-work query tracks from 25 works;
- 8 out-of-library tracks are not included in this same-work comparison.

Queries use the complete non-overlapping 10-second segments. All audio is
mono at 22,050 Hz. The cached feature is CQT-derived Chroma with hop length
512. Each segment has a `12 x 431` Chroma matrix. Coarse screening and
transposition search are disabled.

## Methods

Frame-wise mean cosine distance compares frame `i` in the query with frame `i`
in the reference and averages the cosine distances. It requires the two
sequences to have the same number of frames and does not move one sequence in
time.

Ordinary DTW builds a frame-to-frame distance matrix and finds a lowest-cost
path from the first frame to the last frame. It can match similar patterns
that occur at different speeds or with small timing shifts. The reported DTW
score is the accumulated path cost divided by the path length.

Both methods use the same work-level aggregation:

1. for each query segment and reference track, keep the best reference
   segment;
2. combine the resulting scores for a reference track with their median;
3. keep the best track score for each work and rank works from low to high.

## Run the experiment

Run from the project root. The default runs the fast mean-cosine method:

```bash
python scripts/evaluation/e02_alignment/compare_methods.py \
  --methods mean_cosine
```

To run both methods in one new output directory, use:

```bash
python scripts/evaluation/e02_alignment/compare_methods.py \
  --methods mean_cosine,dtw \
  --output-dir results/runs/e2_alignment_comparison_direct_v1
```

The direct DTW run is expensive. A quick check is:

```bash
python scripts/evaluation/e02_alignment/compare_methods.py \
  --methods mean_cosine \
  --max-query-tracks 1 \
  --max-segments-per-query 1 \
  --output-dir results/runs/e2_alignment_comparison_check_v1
```

Always use a new or empty output directory. The script uses eight Numba
threads and batches 64 reference segments by default. Feature extraction is
not included in the query time.

## Results

The official comparison used the mean-cosine output from this experiment and
the ordinary-DTW CQT-Chroma baseline from the same E1 data and settings:

| Method | Top-1 | Recall@5 | Recall@10 | MRR | Mean query time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frame-wise mean cosine | 15.4% | 38.5% | 53.8% | 0.283 | 1.26 s |
| Ordinary DTW | 76.9% | 80.8% | 84.6% | 0.789 | 59.9 s |

The DTW result is reused from the E1 CQT-Chroma baseline so the full DTW
calculation is not repeated. A direct rerun can have a different time because
of compilation and system load, while the ranking metrics should be the same.

Results are written under `results/runs/e2_alignment_comparison_v1/`:

- `mean_cosine/` and `dtw/` contain per-query ranking tables when the method
  is run;
- `queries.csv` contains correct-work ranks and query times;
- `summary.csv` contains the aggregate metrics.

Recall@K is the share of query recordings whose correct work appears in the
first K results. These are same-work retrieval results and do not define a
same-work acceptance threshold or an out-of-library rejection rule.

The result shows that ordinary DTW is more robust to speed differences and time
shifts on this dataset. It also gives much better retrieval results, but has a
higher computation cost.
