# Comparing two Chroma sources

Run from the project root:

```bash
python scripts/evaluation/e01_chroma_source/compare_retrieval.py
```

The comparison uses the medium dataset: 80 reference tracks and 26 alternate
recordings of 25 works. The eight out-of-library tracks are excluded. Each
query uses all its complete 10-second segments. Both sources use hop length
512, 22,050 Hz audio, and 12-bin Chroma with 431 frames per segment.

The two inputs are the cached CQT-Chroma and STFT-Chroma directories under
`data/features/`. STFT-Chroma was computed from magnitude STFT with a 4096-sample
Hann window, FFT size 4096 and tuning fixed at zero. This compares the existing
two extraction pipelines; their frequency ranges and pitch weighting differ.

Both runs use ordinary DTW without coarse screening or transposition search.
Every query segment is compared with all 3,332 reference segments. For each
query segment and reference track, the lowest score is kept. The median of
these scores ranks the reference tracks, using the existing aggregation code.

The default is eight Numba threads and 64 reference segments per batch.
Compilation is warmed up before timing each source. Query time includes
loading cached query Chroma, matching, and aggregation. It excludes reference
loading, audio preprocessing, feature extraction, and result writing.
Reference loading time is reported separately. CQT runs first, then STFT;
these are single-run timings, not repeated timing estimates.

Results are saved under `results/runs/chroma_source_comparison_v1/`:

- One CSV per source and query contains all 80 work ranks and segment evidence.
- `queries.csv` records the correct work's rank and time for each finished query.
- `summary.csv` contains metrics for each fully completed source.

Top-1, Recall@5, Recall@10 and MRR are averaged over query recordings. There
is one relevant work per query, so Recall@K is the share of queries whose
correct work appears in the first K results.

For an initial check:

```bash
python scripts/evaluation/e01_chroma_source/compare_retrieval.py \
  --max-query-tracks 1 --max-segments-per-query 1 \
  --output-dir results/runs/chroma_source_comparison_check_v1
```

Limited runs are marked in the summary. Use an empty output directory for
each run so old and new results cannot be mixed. A stopped run keeps finished
query files but does not resume automatically. Do not treat a partial summary
as a completed comparison.
