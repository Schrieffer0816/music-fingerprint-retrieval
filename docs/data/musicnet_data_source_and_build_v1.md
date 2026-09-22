# MusicNet Data Source and Dataset Construction v1

## 1. Data source

The project uses local MusicNet metadata and WAV audio. The original metadata
contains 330 records. The repository stores only CSV manifests and relative
audio paths; it does not distribute the original audio. `license_status`
remains `pending_source_review` until the source and recording license are
checked.

## 2. Build the full candidate pool

Run:

```bash
python scripts/data/select_musicnet_library.py \
  --metadata "PATH/musicnet_metadata.csv" \
  --audio-root "PATH/musicnet"
```

The script groups records by composer, catalogue number, and full movement.
The smallest MusicNet ID in each group becomes the reference candidate, and
the other recordings become alternate-query candidates. This is a reproducible
de-duplication rule, not a recording-quality ranking.

The current metadata produces:

- `musicnet_reference_full_v1.csv`: 304 reference candidates;
- `musicnet_query_candidates_full_v1.csv`: 26 same-work query recordings from
  25 different works.

The script checks basic WAV structure. It does not copy audio or extract
features.

## 3. Small frozen set

The small frozen set is used for quick and smoke tests:

```bash
python scripts/data/freeze_small_dataset.py
```

The output is `data/manifests/musicnet_small_frozen_v1.csv`. It contains 20
reference tracks plus the original development, validation, test, and
out-of-library queries. It is not the formal four-group comparison dataset.

The Canon extension is kept separately in
`data/manifests/musicnet_small_frozen_canon_v1.csv`.

## 4. Medium fixed-comparison dataset

The four comparison experiments use fixed data. They do not involve model
training, parameter search, or threshold tuning, so all configurations use
one common reference library and one common query set.

Run:

```bash
python scripts/data/build_e14_medium_manifest.py
```

Output:

```text
data/manifests/musicnet_e14_medium_v1.csv
```

The manifest contains:

| Role | Count | Purpose |
| --- | ---: | --- |
| `reference_library` | 80 | Common reference library for the four comparisons |
| `evaluation_query` | 26 | Same-work alternate recordings |
| `out_of_library_query` | 8 | Optional library-rejection check |

Selection rules:

1. Keep all 25 works represented by the 26 alternate recordings.
2. Add the reference track for each of those 25 works.
3. Select 55 additional reference candidates by cycling through composer and
   ensemble groups, giving 80 reference tracks in total.
4. Select 8 works not present in the reference library as optional
   out-of-library queries.
5. Check unique track IDs, no reference/query overlap, and valid
   `reference_track_id` links for all same-work queries.

The script creates only a CSV manifest. It does not copy audio, create
segments, or extract features.

## 5. Segmentation and feature extraction

After reviewing a manifest, create complete non-overlapping 10-second
segments:

```bash
python scripts/preprocessing/prepare_segments.py \
  --manifest data/manifests/musicnet_e14_medium_v1.csv \
  --output data/processed/musicnet_e14_medium_segments_v1.csv
```

Then run `scripts/preprocessing/extract_features.py`. It supports CQT or STFT
representations and saves NPZ feature files plus a CSV index. CQT output keeps
both CQT and Chroma; STFT output keeps only the final Chroma by default. The
full STFT can be kept only with the explicit `--store-spectral` option. Audio,
segment manifests, feature caches, and run results are local outputs and are
not distributed with the repository.

## 6. Files and scripts

| File/script | Purpose |
| --- | --- |
| `data/manifests/musicnet_reference_full_v1.csv` | Full reference candidate pool |
| `data/manifests/musicnet_query_candidates_full_v1.csv` | Full same-work query candidate pool |
| `data/manifests/musicnet_small_frozen_v1.csv` | Quick smoke-test manifest |
| `data/manifests/musicnet_e14_medium_v1.csv` | Medium fixed-comparison manifest for the four comparisons |
| `scripts/data/select_musicnet_library.py` | Original metadata -> full candidate pool |
| `scripts/data/freeze_small_dataset.py` | Full candidates -> small frozen set |
| `scripts/data/build_e14_medium_manifest.py` | Full candidates -> medium comparison manifest |
| `scripts/preprocessing/prepare_segments.py` | Tracks -> 10-second segment manifest |
| `scripts/preprocessing/extract_features.py` | Segments -> CQT/STFT and Chroma features |
| `src/audio_io.py` | Audio reading, resampling, and slicing |
| `src/features.py` | CQT, STFT, and Chroma extraction |
