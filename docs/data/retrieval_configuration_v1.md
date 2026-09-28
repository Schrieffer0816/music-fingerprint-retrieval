# Retrieval configuration v1

The selected configuration uses CQT-derived Chroma, hop length 512, ordinary DTW, and 50 candidate works. This is a conservative choice supported by a completed combined experiment. It is not the fastest setting or a proven best setting for every instrument.

## Fixed settings

| Item | Value |
| --- | --- |
| Audio | Mono, 22050 Hz |
| Segments | Non-overlapping 10 seconds; discard the short final segment |
| CQT | Minimum frequency 27.5 Hz, 96 bins, 12 bins per octave |
| Chroma | 12 pitch classes, frame-wise L2 normalization |
| Hop length | 512 samples, about 43.1 frames per second |
| Coarse screening | 24 values: 12 means and 12 standard deviations; Euclidean distance |
| Candidate works | 50, or all works if the library is smaller |
| Alignment | Ordinary DTW with cosine distance; accumulated cost divided by path length |
| Track score | Best reference segment for each query segment, then median across query segments |
| Work score | Best track score for the work; smaller is better |
| Output | Top 5 works; no same-work threshold yet |
| Computation | Numba, 8 threads, reference batches of 64 |
| Reference library | 80 tracks and 3332 segments from the medium manifest |

The configuration uses the current feature and audio-query code. Hop length and feature extraction settings are defaults in `src/features.py`; the shell preset fixes the exposed command options. It does not load a separate configuration file or change the defaults of other commands.

## Evidence and tradeoffs

All four comparisons used 26 same-work recordings from 25 works against 80 reference works. These recordings have now informed configuration selection and cannot be described as an untouched independent test set.

| Comparison | Finding | Decision |
| --- | --- | --- |
| Chroma source | STFT Top-1 80.8% (21/26), CQT 76.9% (20/26); Recall@10 both 84.6% | Keep CQT for the first fixed version because its full screening combination has been measured. The small STFT lead remains a valid finding. |
| Alignment | Mean cosine Top-1 15.4%, about 1.3 s/query; DTW 76.9%, about 59.9 s/query in the source comparison | Use ordinary DTW |
| Feature and frame rate | Chroma hop512/1024/2048: Top-1 76.9%/76.9%/73.1%, Recall@10 84.6%/80.8%/88.5%, about 62.1/16.5/4.8 s/query | Keep hop512 for the measured screening combination. Hop1024 is a strong faster alternative, but its combination with K50 has not been measured. |
| CQT without Chroma | Top-1 65.4%/69.2%/61.5% and about 325.5/86.1/22.7 s/query at the three hop lengths | Use Chroma |
| Candidate size | K10/20/50: candidate recall 80.8%/88.5%/100%, about 9.8/20.0/43.8 s/query | Use K50 to avoid observed screening misses |

For the selected combination, Top-1 is 76.9%, Recall@5 80.8%, Recall@10 84.6%, and MRR 0.7896. Candidate recall is 26/26. DTW comparisons fall from 3,748,500 to 2,694,860, a 28.1% reduction. Mean screening plus DTW time is 43.8 seconds per complete query recording, compared with 62.1 seconds for full DTW.

These times use precomputed features after warm-up. They are not end-to-end audio-query times and exclude audio decoding and feature extraction. Reference cache loading is reported separately (about 2.5 seconds in the screening experiment). The selected feature directory occupies 751,922,722 bytes for compressed segment files, including both CQT and Chroma and all roles; this is not Chroma-only storage or runtime memory.

K100 selects all 80 works. Unchanged Top-1 for K10 does not make it safe: five correct works were removed before DTW. Observed 100% candidate recall for K50 does not guarantee recall on new recordings. Cross-instrument performance and rejection thresholds still need separate validation.

## Reproduce the selected settings

Run in Git Bash from the project root, replacing the example input with a real audio file:

```bash
bash configs/retrieval_v1.sh "path/to/query.wav" "results/runs/query_selected_v1.csv"
```

The preset uses the existing local medium feature cache and the whole query recording. It overwrites the named result file if it already exists. It returns rankings, not an accepted/rejected same-work decision. Changing the reference library or feature settings requires a new version and validation before applying a threshold.

## Records and next step

Source results:

- `results/runs/chroma_source_comparison_v1/summary.csv`
- `results/runs/e2_alignment_comparison_v1/summary.csv`
- `results/runs/e3_feature_resolution_v1/summary.csv`
- `results/runs/e4_coarse_screening_v1/summary.csv`

The E2 DTW result reuses the source-comparison baseline (59.9 seconds). The repeated hop512 run in the resolution experiment gave identical ranking metrics and 62.1 seconds. This is timing variation, not a different retrieval setting.

`configs/retrieval_v1.sha256` records hashes of the manifest, feature index, source summaries, preset, and both retrieval entry points. The configuration was prepared on top of Git commit `d4323466c7e5d26244fa85b3ec4224eec714b6bf`. Raw audio and large feature arrays remain local.

The threshold experiment will use all 304 reference tracks in `data/manifests/musicnet_reference_full_v1.csv`. The 26 alternative MusicNet recordings are query candidates, not reference tracks. Prepare a run configuration for the 304-track library and check its coarse-screening recall before choosing a threshold; the preset above uses 80 tracks.

Next, prepare separate same-work and out-of-library validation recordings for the fixed 304-track library. Calculate ROC/AUC, choose a threshold using a stated false-accept target, and then evaluate independent recordings. No threshold, ROC/AUC result, or independent-test claim is established by the 80-track configuration choice.
