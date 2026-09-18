# MusicNet Data Source and Dataset Construction v1

## 1. Data source

The initial candidate library uses local MusicNet data:

- `musicnet_metadata.csv`: metadata for works, movements, ensembles, and sources;
- WAV files under the MusicNet audio root, in `train_data/` and `test_data/`.

The current metadata contains 330 records. The repository stores only CSV files and relative audio paths; it does not distribute the original audio. Users must provide the audio root locally. `license_status` is currently `pending_source_review`: a source name alone does not confirm the usage license of a specific recording.

## 2. Step 1: build the full candidate pool

Run:

```bash
python scripts/data/select_musicnet_library.py \
  --metadata "PATH/musicnet_metadata.csv" \
  --audio-root "PATH/musicnet"
```

The script processes only the original data and does not read recognition results. It groups records by composer, catalogue number, and full movement name. Within each group, the smallest numeric MusicNet ID becomes the temporary reference; the remaining records become alternative query tracks. This is a repeatable rule for removing duplicates, not a ranking of recording quality.

The current 330 records produce:

- `musicnet_reference_full_v1.csv`: 304 reference tracks;
- `musicnet_query_candidates_full_v1.csv`: 26 alternative recordings of the same piece and movement.

The script checks basic WAV structure and data length, but does not copy audio, extract features, or create the frozen split.

### 2.1: build the formal experiment manifest

Run:

```bash
python scripts/data/build_full_experiment_manifest.py
```

This combines the two full CSV files into:

```text
data/manifests/musicnet_full_experiment_v1.csv
```

The combined manifest contains 304 reference tracks and 26 test queries, for 330 unique tracks in total. It marks reference rows with `split=reference` and query rows with `split=test`. Each query is linked to the reference track with the same `work_id` through `reference_track_id`. This is a fixed curated split for the formal experiment; it is not a leave-one-track-out query set for every MusicNet recording.

## 3. Step 2: build the frozen set

Run:

```bash
python scripts/data/freeze_small_dataset.py
```

The script reads only the two full CSV files from Step 1. It does not directly read the original metadata, WAV files, or retrieval results. Based on the project design, it creates the first frozen set:

- 20 reference tracks;
- 12 alternative recordings of the same piece and movement: 4 development, 4 validation, and 4 test queries;
- 5 out-of-library rejection samples relative to the 20-track reference library.

The 20 reference tracks are used for quick runs. They include the first movement of _Moonlight Sonata_, works with other recordings of the same piece, and comparison tracks covering different composers and instruments/ensembles. The exact IDs and split rules are kept in `scripts/data/freeze_small_dataset.py`.

Output:

```text
data/manifests/musicnet_small_frozen_v1.csv
```

The frozen set contains 37 records. Any 10-second segments created later keep the `split` of their source recording and are not randomly reassigned.

After creating the frozen set, run:

```bash
python scripts/preprocessing/prepare_segments.py
```

The script reads the frozen manifest and local WAV files, converts each track to mono, resamples it to 22050 Hz, and makes non-overlapping complete 10-second segments. A final part shorter than 10 seconds is dropped. The script only writes the local segment manifest `data/processed/musicnet_small_segments_v1.csv`; it does not copy or save new audio files. The segment manifest is a local intermediate file.

Then run:

```bash
python scripts/preprocessing/extract_features.py
```

The script extracts a 96-bin log-magnitude CQT and a 12-dimensional Chroma feature for each segment. It saves one file per segment under `data/features/musicnet_small_v1/segments/` and writes the index `musicnet_small_features_v1.csv`. The current defaults are `hop_length=512`, `fmin=A0`, and `bins_per_octave=12`. The feature files and index are local intermediate files.

To inspect the cached features, open `notebooks/feature_exploration.ipynb` in VS Code or Jupyter. The notebook checks all 1,566 feature files for finite values, matching frame counts, and a valid time axis. It plots CQT and Chroma for a target reference, two same-work examples, and an out-of-library example. The plots are for inspection and are not used to tune test results.

## 4. Frozen-set selection rules

The frozen set is not selected automatically from audio-audit results. Instead, track IDs are chosen in advance according to the purpose of each experiment, and `scripts/data/freeze_small_dataset.py` creates the set from these fixed lists. This gives the same manifest on every run and keeps development separate from final testing.

| Data object | Selection rule | Main purpose |
| ----------- | -------------- | ------------ |
| 20 reference tracks | Include the first movement of _Moonlight Sonata_, works with alternative recordings, and representative tracks from different composers and instruments/ensembles | Build a small library that runs quickly and covers same-work matching and diversity comparisons |
| 4 development queries | Choose alternative recordings of the same works for development | Debug audio reading, slicing, feature extraction, and retrieval |
| 4 validation queries | Choose alternative recordings of the same works, separately from development | Select thresholds, segment aggregation, and rejection rules; not used for final reported scores |
| 4 test queries | Reserve alternative recordings of the same works separately from the first two groups | Test same-work retrieval after parameters and rules are fixed |
| 5 out-of-library rejection samples | Choose tracks whose works are not in the 20-track reference library | Check whether the system rejects a query for which the library has no matching work |

The exact IDs and split lists are stored in `scripts/data/freeze_small_dataset.py`. The script also checks that reference and query tracks do not overlap, that the same work/movement unit (`work_id`) does not cross query splits, and that out-of-library samples are not part of the 20-track reference library.

## 5. Data splits and leakage checks

| Data role              | Count | Purpose                                                 |
| ---------------------- | ----: | ------------------------------------------------------- |
| `reference_library`    |    20 | Quick-test retrieval reference library                  |
| `development_query`    |     4 | Debugging the pipeline and parameters                   |
| `validation_query`     |     4 | Selecting thresholds or aggregation rules               |
| `test_query`           |     4 | Same-work/movement testing with fixed parameters        |
| `out_of_library_query` |     5 | Basic rejection test compared with the 20-track library |

The scripts check that reference and query tracks do not overlap, that queries from the same piece and movement unit (`work_id`) do not cross query splits, and that out-of-library works are absent from the 20-track reference library. If the 304-track full reference library is used, the current five out-of-library samples must be redesigned.

## 6. Files and scripts

| File/script                                            | Purpose                                 |
| ------------------------------------------------------ | --------------------------------------- |
| `data/manifests/musicnet_reference_full_v1.csv`        | Full reference candidate CSV file       |
| `data/manifests/musicnet_query_candidates_full_v1.csv` | Full alternative-query CSV file         |
| `data/manifests/musicnet_small_frozen_v1.csv`          | First frozen experiment CSV file        |
| `scripts/data/select_musicnet_library.py`              | Original MusicNet → full candidate pool |
| `scripts/data/build_full_experiment_manifest.py`       | Full reference/query CSVs → formal experiment manifest |
| `scripts/data/freeze_small_dataset.py`                 | Full candidate pool → frozen set        |
| `scripts/preprocessing/prepare_segments.py`            | Frozen tracks → 10-second segment manifest |
| `scripts/preprocessing/extract_features.py`            | Segments → CQT and Chroma features     |
| `src/audio_io.py`                                      | Audio reading, resampling, and slicing |
| `src/features.py`                                      | CQT and Chroma extraction               |
| `notebooks/feature_exploration.ipynb`                  | Feature checks and CQT/Chroma plots     |

## 7. Current scope and limitations

This is a basic experimental dataset and feature baseline. CQT and Chroma features have now been generated for the 1,566 frozen segments, and the F03 exploration notebook checks and plots them. DTW matching, segment-result aggregation, and work-level retrieval are not yet implemented. Complete listening checks, checks of whether recordings are distinct, and license verification are also not finished. Full cross-instrument tests using guitar queries and public demonstrations still require query audio with an open license or recorded by us.
