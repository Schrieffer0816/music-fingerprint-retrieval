# Independent test with the locked threshold

The independent test used the same 304-recording MusicNet reference library and Delta Chroma search as the full-library validation run. The Top-1 acceptance threshold was fixed at **0.265 before this test**. The search settings and threshold were not changed based on the test scores.

## Setup

- Queries: 100 separate 30-second clips from MAESTRO and GAPS: 40 in-library clips (32 piano, 8 guitar) and 60 out-of-library clips (48 piano, 12 guitar).
- The validation and test lists share no source recording, query file, or query audio hash. Two clips from one test recording are still related samples.
- Features: CQT-derived Chroma, then pure Delta Chroma with a five-frame half-window; 22,050 Hz sample rate and 1,024-sample hop.
- Search: all 304 full recordings, rolling subsequence DTW with covered-frame step costs, no coarse screening or pitch shift, and eight reference-worker processes.
- Decision: accept the Top-1 result only when its distance is at most 0.265. Ranking and acceptance are reported separately.

## Results

| Group | Top-1 correct | Target in Top-5 | Accepted by threshold | Correct and accepted |
| --- | ---: | ---: | ---: | ---: |
| Piano positives (32) | 32 | 32 | 30 | 30 |
| Guitar positives (8) | 4 | 4 | 2 | 2 |
| All positives (40) | 36 | 36 | 32 | 32 |

Among the 60 out-of-library clips, **1 was wrongly accepted**: 0/48 piano and 1/12 guitar. At this fixed threshold, the positive acceptance rate was **32/40 (80%)** and the negative false-acceptance rate was **1/60 (1.7%)**. The Top-1 distance ROC AUC was **0.9413**; this AUC describes the test scores and was not used to move the threshold. Mean processing time was **6.9 seconds per query** on this machine.

Four positives ranked the correct work first but were rejected by the threshold: `POS_31_Q2`, `POS_33_Q2`, `POS_37_Q1`, and `POS_39_Q1`. Four guitar positives did not place the target in the Top-5: `POS_38_Q1`, `POS_39_Q2`, `POS_40_Q1`, and `POS_40_Q2`. The wrongly accepted negative was `NEG_55_Q2` (GAPS `086_yf1wc`, labeled Bach BWV 788), with a Top-1 distance of **0.262574** against MusicNet `2219` (Bach BWV 1009, Courante). Its 30-second query has nonzero audio energy throughout; it is not a silent-clip artifact. Its source identity and clip interval still need listening review.

## Limits and files

The provisional test list has only eight guitar positives, and different clips from the same recording are not independent performances. The current results support piano matching more strongly than cross-instrument matching.

Run from the project root:

```bash
./.venv/Scripts/python.exe scripts/evaluation/threshold/run_independent_test.py --workers 8 --resume
```

The runner saves `summary.csv`, one 304-row `*_pairs.csv` per query, and `metrics.json` in `results/runs/independent_test_delta_hop1024_v1/`. These local run files are not tracked by Git. The manifest is `data/manifests/threshold_test_provisional_v1.csv`.
