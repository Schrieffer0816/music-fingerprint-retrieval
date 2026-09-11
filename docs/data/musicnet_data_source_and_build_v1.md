# MusicNet Data Source and Dataset Construction v1

## 1. Data source

The initial candidate library uses local MusicNet data:

- `musicnet_metadata.csv`: metadata for works, movements, ensembles, and sources;
- WAV files under the MusicNet audio root, in `train_data/` and `test_data/`.

The current metadata contains 330 records. The repository stores only CSV files and relative audio paths; it does not distribute the original audio. Users must provide the audio root locally. `license_status` is currently `pending_source_review`: a source name alone does not confirm the usage license of a specific recording.

## 2. Step 1: build the full candidate pool

Run:

```bash
python scripts/select_musicnet_library.py \
  --metadata "PATH/musicnet_metadata.csv" \
  --audio-root "PATH/musicnet"
```

The script processes only the original data and does not read recognition results. It groups records by composer, catalogue number, and full movement name. Within each group, the smallest numeric MusicNet ID becomes the temporary reference; the remaining records become alternative query tracks. This is a repeatable rule for removing duplicates, not a ranking of recording quality.

The current 330 records produce:

- `musicnet_reference_full_v1.csv`: 304 reference tracks;
- `musicnet_query_candidates_full_v1.csv`: 26 alternative recordings of the same piece and movement.

The script checks basic WAV structure and data length, but does not copy audio, extract features, or create the frozen split.

## 3. Step 2: build the frozen set

Run:

```bash
python scripts/freeze_small_dataset.py
```

The script reads only the two full CSV files from Step 1. It does not directly read the original metadata, WAV files, or retrieval results. Based on the project design, it creates the first frozen set:

- 20 reference tracks;
- 12 alternative recordings of the same piece and movement: 4 development, 4 validation, and 4 test queries;
- 5 out-of-library rejection samples relative to the 20-track reference library.

The 20 reference tracks are used for quick runs. They include the first movement of _Moonlight Sonata_, works with other recordings of the same piece, and comparison tracks covering different composers and instruments/ensembles. The exact IDs and split rules are kept in `scripts/freeze_small_dataset.py`.

Output:

```text
data/manifests/musicnet_small_frozen_v1.csv
```

The frozen set contains 37 records. Any 10-second segments created later keep the `split` of their source recording and are not randomly reassigned.

## 4. Frozen-set selection rules

The frozen set is not selected automatically from audio-audit results. Instead, track IDs are chosen in advance according to the purpose of each experiment, and `scripts/freeze_small_dataset.py` creates the set from these fixed lists. This gives the same manifest on every run and keeps development separate from final testing.

| Data object | Selection rule | Main purpose |
| ----------- | -------------- | ------------ |
| 20 reference tracks | Include the first movement of _Moonlight Sonata_, works with alternative recordings, and representative tracks from different composers and instruments/ensembles | Build a small library that runs quickly and covers same-work matching and diversity comparisons |
| 4 development queries | Choose alternative recordings of the same works for development | Debug audio reading, slicing, feature extraction, and retrieval |
| 4 validation queries | Choose alternative recordings of the same works, separately from development | Select thresholds, segment aggregation, and rejection rules; not used for final reported scores |
| 4 test queries | Reserve alternative recordings of the same works separately from the first two groups | Test same-work retrieval after parameters and rules are fixed |
| 5 out-of-library rejection samples | Choose tracks whose works are not in the 20-track reference library | Check whether the system rejects a query for which the library has no matching work |

The exact IDs and split lists are stored in `scripts/freeze_small_dataset.py`. The script also checks that reference and query tracks do not overlap, that the same work/movement unit (`work_id`) does not cross query splits, and that out-of-library samples are not part of the 20-track reference library.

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
| `scripts/select_musicnet_library.py`                   | Original MusicNet → full candidate pool |
| `scripts/freeze_small_dataset.py`                      | Full candidate pool → frozen set        |

## 7. Current scope and limitations

This is a basic experimental dataset based on metadata. Complete listening checks, checks of whether recordings are distinct, and license verification are not yet finished, and CQT, Chroma, and DTW features have not yet been generated. The MusicNet CSV files support initial retrieval development for the same piece and movement. Full cross-instrument tests using guitar queries and public demonstrations still require query audio with an open license or recorded by us.
