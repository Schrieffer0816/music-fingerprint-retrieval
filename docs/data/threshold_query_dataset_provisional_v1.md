# Provisional validation and test queries

This version fixes the current 30-second query clips for threshold validation and independent testing. The reference library is the 304-track `musicnet_reference_full_v1.csv`. Queries come from MAESTRO piano recordings and GAPS guitar recordings. The audio files stay local; the CSV files record their relative paths and SHA-256 hashes.

## How the queries were chosen

The tracked source-selection file is `data/manifests/threshold_query_candidates_provisional_v1.csv`. It has one row per proposed clip: 200 assigned queries and 6 reserve clips. It records the source recording, intended MusicNet work for positives, split, movement range used for selection, exact start and end times, and review flags. The choice of works and recordings came from reviewing MAESTRO and GAPS metadata and saved movement notes; it was not an automatic random sample.

Each split has 20 in-library movement units and 30 out-of-library candidate works. Each unit supplies two non-overlapping 30-second clips. Where a reviewed movement interval was available, clips were selected inside it. Other clips were selected within the full recording and remain flagged for boundary review. The two positions were placed toward the earlier and later parts of the usable range, with a small boundary guard. A one-second energy check could shift a position nearby to avoid long low-energy spans; it did not verify the musical identity. The exact chosen seconds are stored in the CSV, so they do not need to be guessed again. Positive target IDs must exist in the 304-track MusicNet reference list. Source recordings and named composition groups do not cross between the two query splits. The same MusicNet reference library is shared by both splits, as required for retrieval.

| Split            |      In-library queries |   Out-of-library queries | Total |
| ---------------- | ----------------------: | -----------------------: | ----: |
| Validation       | 40 (32 MAESTRO, 8 GAPS) | 60 (48 MAESTRO, 12 GAPS) |   100 |
| Independent test | 40 (32 MAESTRO, 8 GAPS) | 60 (48 MAESTRO, 12 GAPS) |   100 |

Each candidate supplies two non-overlapping clips. Clips from the same recording are related samples, not two independent performances. Validation and test share no source recording or named composition group. Six reserve clips are not part of either frozen split.

The output files are `data/manifests/threshold_validation_provisional_v1.csv` and `data/manifests/threshold_test_provisional_v1.csv`. Each row gives the query ID, split, label, source, target MusicNet work ID for positive queries, 30-second interval, local clip path, file hash, and review status. A blank target work ID means the query is labeled out of library. The six reserve rows stay in the source-selection file but are not copied into either output file.

This is a **provisional** freeze. The clip files have been checked for existence, exact 30-second length, mono audio, 22,050 Hz sample rate, non-overlap, and duplicate file hashes. They have not all been individually approved by listening. Some source identities and GAPS movement mappings also retain review flags in the CSV. Keep those flags when analyzing results; do not describe this set as fully audited. If a clip or label changes, create a new version rather than replacing these files.

Choose a threshold with validation queries only. Do not inspect test outcomes or tune settings on the independent test split before the threshold is locked. Final reported metrics should identify any labels that remained provisional.

To check or rebuild the manifests, put the original MAESTRO and GAPS WAV files at the relative paths in the source-selection file, then run `python scripts/data/freeze_threshold_queries.py --output-dir <new-directory>`. Existing query WAV files are checked but never overwritten. If those clips are missing, add `--write-missing-audio` to recreate them from the recorded intervals as mono 22,050 Hz PCM WAV files. The script refuses to overwrite existing output CSV files. Compare the new file hashes with the v1 hashes below; different source-audio versions may produce different query hashes. The original datasets themselves are not distributed in this repository.

SHA-256 of the tracked source-selection file: `dcd77f0bda846fe6507bb0e2fd3983f036154ba639a5912d1e9373cf6621722b`.

SHA-256 of the 304-track reference list: `0b71f4d6ee798c37e9d740b10b4aff7e9e6482f28e254170fc784e0d3da9ae48`.

SHA-256 of validation CSV: `a1fef6a6d6a3238b3ec00b549d91a26894760e6f9b162ffed91f20ab499f9df2`.

SHA-256 of test CSV: `6fba7067fabe4293f5e0d2f914851ff3daebce077e44e6e42cde6e619b467d04`.
