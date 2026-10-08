# Cross-Instrument Music Fingerprint Retrieval Lab Report

This project asks two related questions: which work in a reference library is closest to a query recording, and whether that result is strong enough to accept as the same work. This report follows the experiments from a small comparison library to full-library validation and then to an independent test. The final test queries were not used to select the method or threshold.

## Experiment Design

The first comparisons used a medium MusicNet library of 80 reference recordings from 80 works. There were 26 alternate recordings of 25 works for same-work retrieval. These 26 queries were used to compare methods, so they are **not** an untouched test set. The later evaluation used all 304 selected MusicNet reference recordings. Separate 30-second queries from MAESTRO and GAPS formed a 100-clip validation set and a 100-clip independent test set. Each set had 40 in-library clips and 60 out-of-library clips. The validation set was used to choose the later method and acceptance threshold; the independent test set was reserved for evaluation.

The experiments measured two different tasks. **Retrieval** asks whether the correct work appears at rank 1 or within the first five works. **Acceptance** asks whether the Top-1 distance is low enough to call it a possible same-work match. A correct rank does not always pass the acceptance rule, and a low distance does not prove musical identity.

## Controlled Comparisons on the Medium Library

The early system split recordings into non-overlapping 10-second segments, compared query and reference segments, and combined segment scores into a work ranking. These experiments kept the 80-work library and the 26 same-work queries fixed while changing one main component at a time.

| Comparison | Main result on 26 queries | What it showed |
| --- | --- | --- |
| Chroma source | STFT-derived Chroma: Top-1 **21/26 (80.8%)**; CQT-derived Chroma: **20/26 (76.9%)** | STFT had a small lead in this test. CQT was retained in the first fixed pipeline because the complete CQT screening setup had also been measured; the STFT result was not dismissed. |
| Alignment | Frame-wise mean cosine distance: Top-1 **4/26 (15.4%)**, about **1.3 s/query**; ordinary DTW: **20/26 (76.9%)**, about **59.9 s/query** | DTW handled speed and timing differences much better, at a higher computation cost. |
| Feature type and hop length | CQT-derived Chroma at hops 512 and 1024 both reached **20/26 (76.9%)** Top-1; mean times were about **62.1** and **16.5 s/query**. At hop 1024, log-magnitude CQT reached **18/26 (69.2%)** and took about **86.1 s/query**. | Chroma was more effective and faster than the tested 96-bin CQT feature. Fewer frames greatly reduced DTW time on this dataset. |
| Coarse screening | On 80 works, Top-10 candidates kept **21/26** correct works; Top-50 kept **26/26** and reduced DTW comparisons by **28.1%**. | A faster first stage can remove the true work before DTW. Candidate recall must be checked, not just final Top-1. |

These are same-work retrieval comparisons, not tests of out-of-library rejection. Timings used cached features and different experiment runs, so they are not an end-to-end speed benchmark. The [80-work baseline record](data/retrieval_configuration_v1.md) kept CQT-derived Chroma, hop 512, ordinary DTW, and 50 candidate works as a **historical preset**, not as the final full-library method. The individual [Chroma-source](experiments/e01_chroma_source/chroma_source_comparison.md), [alignment](experiments/e02_alignment/alignment_comparison.md), [feature-resolution](experiments/e03_feature_resolution/feature_resolution_comparison.md), and [screening](experiments/e04_coarse_screening/coarse_screening_comparison.md) notes give the full settings.

## Full-Library Validation and Method Choice

In the 80-work experiment, screening kept the correct work for all 26 queries when it selected 50 candidates. With the 304-work library, the same candidate limit kept the correct work for only **29/40** positive queries and **0/8** guitar queries. Later experiments therefore ran DTW on all 304 works. This prevents screening from removing the correct work, but it requires more computation.

The first full-library baseline still used 10-second query and reference segments with ordinary DTW. The later methods kept each recording continuous and used **subsequence DTW** to find the best interval inside a full reference recording. They also used hop 1024, cached reference features, a Numba rolling-DTW implementation, and eight CPU processes. Rolling DTW stores only the rows needed for scoring, reducing memory use; it does not change the distance rule. For the Top-5 matches, the system can restore paths to estimate matching time intervals.

| Validation method | Positive Top-1 | Positive Recall@5 | Guitar Top-1 | ROC AUC | Mean time/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10-second segment baseline | 17/40 | 21/40 | 0/8 | 0.4246 | 13.9 s |
| Full-recording Chroma | 32/40 | 32/40 | 0/8 | 0.8550 | 7.2 s |
| Full-recording Delta Chroma | 34/40 | 35/40 | 2/8 | 0.9054 | 8.0 s |

The two full-recording rows used the same queries, reference library, hop length, and DTW rules. Delta Chroma focuses on changes between nearby frames rather than only the pitch classes present at each moment. Its result supports choosing **pure Delta Chroma** over ordinary Chroma for this validation set, although the experiment does not prove why it improved and guitar matching remained weak. The segment baseline differs in several ways, so its lower result cannot be explained by subsequence DTW alone. The shorter feature sequence, caching, rolling memory use, and reference parallelism also affected runtime.

The chosen full-library setting was CQT-derived Delta Chroma, hop 1024, subsequence DTW across all 304 works, **no coarse screening, and no pitch-shift search**. The fixed rule accepted a Top-1 distance of **0.265 or lower**. Applied to the validation scores, this rule accepted **30/40** positives, all with the correct Top-1 work, and **0/60** out-of-library negatives. The threshold was then locked before the independent test. The [full-library validation note](experiments/full_library_validation/full_library_validation_v1.md) records the comparison; the later threshold choice is reflected in the independent-test runner and results. Validation queries informed this choice and must not be reported as independent test data.

## Independent Test

### Data and fixed method

The reference library contained 304 MusicNet recordings, one per work. The test list contained 100 clips, each 30 seconds long: 40 in-library queries (32 piano and 8 guitar) and 60 out-of-library queries (48 piano and 12 guitar). The validation and test lists shared no source recording, query file, or query audio hash. Two clips from the same test recording are still related samples, not two independent performances.

For each query, the system calculated Chroma from a constant-Q transform (CQT), then used the change in Chroma over time, called Delta Chroma. It searched every full reference recording with subsequence dynamic time warping (DTW) and ranked the works by distance. The audio sample rate was 22,050 Hz, the hop length was 1,024 samples, and the Delta Chroma half-window was five frames. The search did not use coarse screening or pitch shifts. Eight CPU processes divided the reference recordings. A lower distance meant a closer match under this method.

The acceptance rule was fixed **before** this test: accept the Top-1 work only when its distance is **0.265 or lower**. This threshold came from the validation set. The independent test was not used to change it.

### Results

| In-library query group | Top-1 correct | Correct work in Top-5 | Correct and accepted |
| --- | ---: | ---: | ---: |
| Piano | 32/32 | 32/32 | 30/32 |
| Guitar | 4/8 | 4/8 | 2/8 |
| All | 36/40 | 36/40 | 32/40 |

Of the 60 out-of-library queries, **one was wrongly accepted**: 0/48 piano queries and 1/12 guitar queries. At the fixed threshold, the positive acceptance rate was **32/40 (80%)**, while the false-acceptance rate was **1/60 (1.7%)**. The area under the ROC curve (AUC), calculated from the Top-1 distances, was **0.9413**. AUC describes how well the scores separated the two groups; it was not used to choose another threshold. Mean processing time was **6.9 seconds per query** on the test machine.

### What the errors show

Four queries ranked the correct work first but were rejected because their distances exceeded 0.265: `POS_31_Q2`, `POS_33_Q2`, `POS_37_Q1`, and `POS_39_Q1`. This shows why retrieval rank and acceptance must be reported separately. Four guitar queries did not place the target work in the Top-5: `POS_38_Q1`, `POS_39_Q2`, `POS_40_Q1`, and `POS_40_Q2`. Piano matching was much stronger than guitar-to-reference matching in this test.

The one wrongly accepted out-of-library query was `NEG_55_Q2`, a GAPS guitar clip labeled Bach BWV 788. Its Top-1 result was MusicNet `2219` (Bach BWV 1009, Courante), with a distance of **0.262574**, just below the fixed threshold. A basic audio check found nonzero energy throughout the clip, so it was not simply a silent query. The recording identity and clip interval still need listening review. This single case does not justify changing the threshold after the test.

### Limits

The query manifest still marks all 100 clips as needing listening review, and some work or movement labels are provisional. The reported numbers therefore describe the **current labels**, not a fully audited ground truth. The guitar-positive group has only eight clips. Clips from the same recording are related, so the 100 clips must not be described as 100 independent performances. These results support piano retrieval more strongly than reliable cross-instrument identification.

The [independent-test note](experiments/independent_test/independent_test_v1.md) gives the full setup and case list. The [test runner](../scripts/evaluation/threshold/run_independent_test.py) saves the per-query scores and metrics under `results/runs/independent_test_delta_hop1024_v1/` when run locally.

## Canon Demo Case

To check the demo with a guitar arrangement, one piano recording of Pachelbel's *Canon in D* was added to the 304 MusicNet references, making a 305-recording demo library. The validation set kept its original 100 queries and added two non-overlapping 30-second clips from one GAPS Canon guitar recording. The correct work ranked first for one clip and third for the other, so both reached the Top 5. Only the first clip passed the 0.265 acceptance threshold. In the expanded set of 102 validation queries, 35 of 42 positives had a correct Top-1 result, 31 were correctly accepted, and none of the 60 negatives was falsely accepted. The demo therefore kept the 0.265 threshold without retuning it based on the Canon results.

Two more queries came from another guitarist's Aitua recording. Both ranked Canon first, with distances of **0.2576** and **0.2703**; only the first passed the threshold. The Canon clips came from two guitar performances, and clips from the same recording are not independent performances. These results support the demo and provide an extra check, but they do not replace the independent test above, which used 304 references. No new independent test has been run on the 305-recording demo library. The [Canon validation note](experiments/canon_validation/canon_validation_v2.md) gives the data and matched intervals.
