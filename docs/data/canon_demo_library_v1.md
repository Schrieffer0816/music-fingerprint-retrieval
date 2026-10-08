# Canon Demo Reference Library

The Canon demo library has 305 full reference recordings: the existing 304 MusicNet works plus one piano recording of Pachelbel's Canon. It uses the same full-recording CQT-derived Chroma settings as the current search page: mono audio at 22,050 Hz and hop length 1024. This is a separate demo library, not a change to the 304-work validation or test library.

The Canon source is `data/raw/canon/pachelbel_canon_piano_lee_galloway.wav`. Its entry came from `data/manifests/musicnet_small_frozen_canon_v1.csv`, which records Lee Galloway, Wikimedia Commons, and CC BY-SA 3.0. The source and license must be checked again before publishing any audio in an application video.

Run this from the project root:

```bash
./.venv/Scripts/python.exe scripts/data/build_canon_demo_library.py
```

The script writes a new metadata manifest at `data/manifests/musicnet_canon_demo_full_v1.csv`. It reuses all 304 cached MusicNet feature files in `data/features/musicnet_reference_full_cqt_hop1024_v1/`, extracts only the Canon piano full-recording feature, and writes a separate 305-row feature index in the same feature directory. The original 304-row manifest, index, and feature files remain unchanged. Re-running the script checks and reuses matching outputs instead of rebuilding them.

The demo page now loads this library by default:

```bash
./.venv/Scripts/python.exe app/demo.py
```

The 0.265 threshold was checked again on 102 validation queries against this 305-work library. For 30-second queries, the page shows the Top-5 and a provisional Top-1 threshold decision. Other query lengths show rankings only. The two new GAPS Canon guitar clips placed the correct work at ranks 1 and 3; a separate Aitua guitar check placed it at rank 1 for both clips. See the [Canon validation experiment](../experiments/canon_validation/canon_validation_v2.md) for scores and limitations. Generated feature files and the feature index stay local and are ignored by Git.
