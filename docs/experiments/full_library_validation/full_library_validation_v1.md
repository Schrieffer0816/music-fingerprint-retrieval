# Full-library validation: segment DTW and subsequence DTW

This experiment follows the 80-track [retrieval configuration v1](../../data/retrieval_configuration_v1.md). That configuration was selected with 26 alternate MusicNet recordings. We then kept 304 MusicNet recordings as the reference library and tested new queries from MAESTRO and GAPS. The v1 preset remains a record of the earlier 80-track system; the runs below are validation experiments, not a replacement preset.

## Data and evaluation rules

- Reference library: 304 MusicNet recordings, one per work.
- Validation queries: 100 fixed 30-second clips, including 40 in-library and 60 out-of-library clips. The positive clips include 32 piano and 8 guitar queries.
- Independent test queries: a separate set of 100 clips. It was not used in these runs.
- Ranking: Top-1 and Recall@5 count a positive query as correct when its target work reaches that rank. ROC AUC uses each query's best library distance; a smaller distance is stronger evidence for an in-library match.

The query lists are described in [the query dataset note](../../data/threshold_query_dataset_provisional_v1.md). The lists are provisional: some movement labels and clips still need listening review. Two clips from the same recording are related samples, not independent performances.

## Methods

| Run | Query and reference matching | Feature and search |
| --- | --- | --- |
| Segment baseline | Split a 30-second query into three 10-second parts and compare them with 11,001 reference segments. Combine the matches into a work ranking. | CQT-derived Chroma, hop 512, ordinary DTW, no coarse screening. |
| Full-track Chroma | Keep each query and reference recording continuous. Find the best matching interval in each reference. | CQT-derived Chroma, hop 1024, subsequence DTW, no coarse screening or pitch shift. |
| Full-track Delta Chroma | Use the same full-track search and reference library. Compute a centered Chroma time difference with a half-window of five frames. | Pure Delta Chroma, hop 1024, the same subsequence DTW, no coarse screening or pitch shift. |

The full-track runs score all 304 references with Numba rolling DTW, then restore alignment paths for the Top-5 matches. They use eight CPU processes to divide work by reference recording. The DTW step cost includes crossed frames and is divided by the number of query frames. Cached reference features avoid repeated WAV decoding. Rolling DTW reduces memory use; the shorter frame sequence and parallel work also help the runs finish faster.

## Validation results

| Run | Positive Top-1 | Positive Recall@5 | ROC AUC | Guitar Top-1 | Guitar Recall@5 | Mean wall time per query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Segment baseline | 17/40 | 21/40 | 0.4246 | 0/8 | 0/8 | 13.9 s |
| Full-track Chroma | 32/40 | 32/40 | 0.8550 | 0/8 | 0/8 | 7.2 s |
| Full-track Delta Chroma | 34/40 | 35/40 | 0.9054 | 2/8 | 3/8 | 8.0 s |

The full-track Chroma and Delta Chroma runs use the same queries, references, hop length, and DTW rules, so their difference tests the feature choice. Delta Chroma improved the overall result on this validation set, but took about 0.8 seconds more per query than Chroma. Both full-track runs differ from the segment baseline in several ways. The improvement over that baseline cannot be assigned to one change alone. Guitar matching remains difficult.

These AUC values describe score separation on the validation set. The result files also contain validation-based threshold candidates; no final acceptance threshold has been locked. The independent test set has not been evaluated.

## Reproduce the full-track comparison

Run from the project root in Git Bash after installing `requirements.txt` and placing the source audio at the paths in the manifests. The commands use the existing local files when `--resume` is set:

```bash
./.venv/Scripts/python.exe scripts/preprocessing/extract_full_recording_features.py --resume
./.venv/Scripts/python.exe scripts/evaluation/threshold/run_validation_rolling_hop1024.py --workers 8 --resume
./.venv/Scripts/python.exe scripts/evaluation/threshold/summarize_rolling_hop1024_validation.py
./.venv/Scripts/python.exe scripts/evaluation/threshold/compare_validation_delta_hop1024.py --workers 8 --resume
```

The first command creates the full-recording feature index under `data/features/musicnet_reference_full_cqt_hop1024_v1/`. The next two commands run and check the Chroma baseline. The last command runs Delta Chroma and checks both methods on all 100 queries and 304 references. The older segment baseline can be rebuilt with the steps in [the full reference library note](../../data/full_reference_screening_v1.md) and `scripts/evaluation/threshold/run_validation_exhaustive.py`.

The code needed to reproduce this comparison is grouped by stage:

| Stage | New or changed code |
| --- | --- |
| 304-track segment baseline and coarse check | `scripts/preprocessing/prepare_segments.py`, `scripts/retrieval/run_work_level_retrieval_from_audio.py`, `scripts/evaluation/threshold/check_coarse_recall.py`, `scripts/evaluation/threshold/run_validation_exhaustive.py` |
| Full-recording comparison | `scripts/preprocessing/extract_full_recording_features.py`, `src/subsequence_dtw.py`, `src/chroma_delta.py`, `scripts/evaluation/threshold/rolling_dtw_utils.py`, `scripts/evaluation/threshold/run_validation_rolling_hop1024.py`, `scripts/evaluation/threshold/summarize_rolling_hop1024_validation.py`, `scripts/evaluation/threshold/compare_validation_delta_hop1024.py` |

The older shared audio and feature modules and the dataset manifests are already in the repository. `requirements.txt` includes the memory sampler used by the new runners.
