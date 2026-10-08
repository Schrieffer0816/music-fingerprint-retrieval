# Canon validation extension (v2)

## Data and method

This experiment keeps the original 100 validation queries and adds two non-overlapping 30-second guitar clips from GAPS recording `365_4y1wc.wav` (Pachelbel's _Canon in D_). The clips cover 30–60 s and 120–150 s of the source recording. Both have continuous audio energy in a basic check. They come from the **same recording**, so they are not two independent performances.

The new [validation manifest](../../../data/manifests/threshold_validation_canon_v2.csv) has 102 queries: 42 in-library positives and 60 out-of-library negatives. The independent test set was not changed. The [305-work reference manifest](../../../data/manifests/musicnet_canon_demo_full_v1.csv) contains the original 304 MusicNet works plus one Canon piano recording. Its full-recording features use a 22,050 Hz sample rate and a CQT hop length of 1,024 samples.

The run uses Delta Chroma and rolling-memory subsequence DTW. 8 worker processes score the 305 references for each query. Run the following command from the project root to rebuild the two clips and manifest:

```bash
./.venv/Scripts/python.exe scripts/data/build_canon_validation_queries.py
```

Run the validation with:

```bash
./.venv/Scripts/python.exe scripts/evaluation/threshold/run_canon_validation.py --workers 8 --resume
```

The run writes ignored local results to `results/runs/threshold_validation_canon_rolling_hop1024_v2/`: a 102-row `summary.csv`, one 305-row score file and one Top-5 interval file per query, `metrics.json`, and `roc_points.csv`.

## Results

| Measure                          |        Result |
| -------------------------------- | ------------: |
| Correct Top-1 among 42 positives |            35 |
| Positive Recall@5                | 37/42 (88.1%) |
| Score ROC AUC                    |        0.9091 |
| Piano positive Top-1             |         32/32 |
| Guitar positive Top-1            |          3/10 |

The first new Canon clip ranked the Canon piano work first, with score **0.1938** and a matched piano interval of **16.347–48.065 s**. The second ranked it third, with target score **0.2807** and matched interval **105.001–133.700 s**. Its top-ranked result was a different work, with score **0.2721**. Both Canon queries therefore reached the Top 5, but only the first reached Top 1.

Adding Canon did not change the Top-1 work or Top-1 score of any of the original 100 validation queries. At the earlier 0.265 threshold, 31/42 positives would be accepted, all 31 with a correct Top-1 work, and 0/60 negatives would be falsely accepted.

Based on these validation results, the demo continues to use **0.265** as the provisional acceptance threshold for the current retrieval settings, 305 reference recordings, and 30-second queries. The priority is to limit false acceptance of out-of-library queries. This run keeps the earlier threshold without retuning it. None of the 60 validation negatives were falsely accepted, but this does not guarantee zero false acceptances for other queries.

The two Canon positives are correlated because they share a source performance, so the validation results should not be treated as an independent test of Canon performance. The original independent test remains separate.

## Supplemental Aitua guitar check

The previously collected Aitua guitar recording was checked separately, without adding it to the validation set or changing the threshold. Two 30-second clips from its version with the 3.8-second intro removed cover 30–60 s and 120–150 s. The same 305 references and retrieval settings were used.

| Aitua clip | Correct work rank |  Score | Decision at 0.265 | Matched piano interval |
| ---------- | ----------------: | -----: | ----------------- | ---------------------- |
| 30–60 s    |                 1 | 0.2576 | Accepted          | 0.093–43.793 s         |
| 120–150 s  |                 1 | 0.2703 | Not accepted      | 111.874–150.790 s      |

Both clips retrieved Canon at Top 1, but the second did not pass the current threshold. These clips are from one more guitar performance, so they are useful for checking the demo, not for reselecting the threshold. Run the check with `./.venv/Scripts/python.exe scripts/evaluation/threshold/check_canon_aitua_guitar.py --workers 8`; its local results are in `results/runs/canon_aitua_guitar_305_check_v1/`.
