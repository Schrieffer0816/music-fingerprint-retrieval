# Full MusicNet reference library and coarse-screening check

The threshold experiment uses all 304 tracks in `data/manifests/musicnet_reference_full_v1.csv`. This is a separate library from the 80-track medium set used to select retrieval configuration v1. The original MusicNet WAV files and extracted features stay local.

## Build the reference features

The 304 recordings produced 11,001 complete, non-overlapping 10-second segments. The short final part of each recording was dropped. Each segment was converted to mono at 22,050 Hz, then processed with CQT (27.5 Hz minimum frequency, 96 bins, 12 bins per octave, hop length 512) and 12-bin Chroma. The local output has 11,001 feature files, about 1.64 GiB in total. A checked feature file has CQT shape `96 × 431` and Chroma shape `12 × 431`.

Run these commands from the project root in Git Bash:

```bash
./.venv/Scripts/python.exe scripts/preprocessing/prepare_segments.py \
  --manifest data/manifests/musicnet_reference_full_v1.csv \
  --audio-root data/raw/musicnet \
  --output data/processed/musicnet_reference_full_segments_v1.csv \
  --split-override reference

./.venv/Scripts/python.exe scripts/preprocessing/extract_features.py \
  --segment-manifest data/processed/musicnet_reference_full_segments_v1.csv \
  --audio-root data/raw/musicnet \
  --output-dir data/features/musicnet_reference_full_cqt_hop512_v1 \
  --index-name musicnet_reference_full_features_v1.csv \
  --representation cqt --hop-length 512
```

The `--split-override reference` option marks the derived segments as reference data without editing the 304-track source list. The retrieval code requires this marker. The feature index and arrays are local generated files, not Git files.

## Check coarse-screening recall

The check used only the 40 provisional in-library queries in `threshold_validation_provisional_v1.csv`. Each 30-second query was divided into three 10-second segments. The same CQT-derived Chroma and 24-value summary used by retrieval ranked the 304 reference works. A hit means that the target work survived the coarse stage; this check did not run DTW or set an acceptance threshold. It did not inspect the independent test queries.

```bash
./.venv/Scripts/python.exe scripts/evaluation/threshold/check_coarse_recall.py \
  --output results/runs/threshold_full_reference_coarse_recall_v1.csv
```

| Candidate works | All validation positives | Piano | Guitar |
| ---: | ---: | ---: | ---: |
| 10 | 22/40 | 22/32 | 0/8 |
| 20 | 26/40 | 26/32 | 0/8 |
| 50 | 29/40 | 29/32 | 0/8 |
| 100 | 33/40 | 31/32 | 2/8 |

At K=50, the target was removed before DTW for 11 of 40 queries. None of the eight guitar queries kept its target. The K=50 setting measured on the 80-work library is therefore not safe to carry over to this 304-work library. Increasing K to 256 kept all 40 targets in this provisional set, but would screen out only 48 of 304 works and is not an efficient final answer.

All 40 query clips still have `needs_listening_review` status. In particular, some GAPS work and movement mappings remain uncertain. These numbers are a pipeline check, not a final cross-instrument accuracy result. Review the labels and clips, then improve or reconsider the coarse stage before selecting a threshold. Do not use the independent test set to choose K.
