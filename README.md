# Cross-Instrument Music Fingerprint Retrieval System

This project explores cross-instrument music retrieval using classical music information retrieval methods. Its goal is to compare a performance excerpt with a reference recording library and return the closest musical works with a match decision. The initial case study uses Pachelbel's *Canon in D major*, with piano recordings as the reference library and an audio recording played on another instrument as the query.

## Motivation

When a piano piece is arranged for guitar, its timbre, tempo, and expression can change, yet listeners may still recognize the work. Can a computer identify that connection across instruments?

Inspired by the idea of audio matching associated with Content ID, this project focuses on different performances of the same work, rather than matching the same recording. It is not a reproduction of Content ID or its internal algorithms.

## Project Goals

The design accepts performance audio excerpts as queries. For a video-based demonstration, retrieval operates on the extracted audio.

The intended outputs are:

- A ranking of candidate works, reference recordings, and matching evidence.
- A match decision that allows uncertain or unmatched results.
- Feature visualizations and a demonstration interface to present the retrieval process.

Ranking answers which work in the library is closest; a distance threshold gives a provisional match decision. Retrieval rankings and threshold decisions have been evaluated separately on validation and independent test queries.

## Approach

The first retrieval baseline used constant-Q transform (CQT) features, Chroma, and ordinary dynamic time warping (DTW) to compare 10-second segments and rank works. It remains available as a baseline for comparison.

The demo calculates Chroma from CQT, then uses Delta Chroma to describe how the pitch-class features change over time. Subsequence DTW searches each full reference recording for a matching interval. Reference features are cached, and Numba rolling DTW with parallel reference scoring reduces computation time and memory use. The demo searches the full reference library.

Completed comparison experiments examined Chroma sources, alignment methods, feature types and frame rates, and coarse screening. Later validation and independent tests evaluated the full-recording method and its acceptance threshold. The results support piano matching more strongly than guitar-to-reference matching; reliable cross-instrument identification still has limitations.

## Data

MusicNet provides the reference recordings. MAESTRO piano and GAPS guitar recordings provide evaluation queries, including same-work and out-of-library examples. The reference library includes piano and other instrumental ensembles.

The repository does not distribute original dataset audio. Source recordings must be used under their respective licenses.

## Local Demo

Install the project dependencies with `python -m pip install -r requirements.txt`, then run `python app/demo.py` and open `http://127.0.0.1:7860`. The demo needs the local MusicNet and Canon recordings and the precomputed full-reference features.

Upload one file of at least 5 seconds: WAV, MP3, FLAC, OGG, or M4A audio, or an MP4 video with an audio track. For video, retrieval uses only the audio. `imageio-ffmpeg` is included in the project requirements to convert these files for retrieval. By default, the page searches 305 reference recordings: 304 MusicNet recordings and one Canon piano recording. Audio longer than 30 seconds is searched as consecutive 30-second segments. A final segment of at least 5 seconds is also searched; a shorter tail is skipped. As each segment finishes, a selector lets the user listen to that query segment and its five closest reference excerpts, with estimated matching intervals. Each full 30-second segment receives a provisional Top-1 decision using the 0.265 distance threshold. The threshold was validated only with WAV queries; decisions for other formats are exploratory. Shorter segments show rankings without a threshold decision. A segment decision does not prove that two recordings are the same work, and the page does not make a whole-recording decision. Longer recordings take more time to search.

## Directory Layout

```text
music-fingerprint-retrieval/
├── README.md
├── docs/                 # Project documentation
├── src/                  # Audio processing, retrieval, and evaluation logic
├── tests/                # Automated checks
├── configs/              # Feature, retrieval, and experiment parameters
├── scripts/              # Entry points grouped by development stage
│   ├── data/             # Dataset selection and frozen manifests
│   ├── preprocessing/    # Audio segmentation and feature extraction
│   ├── retrieval/        # Segment and work-level retrieval
│   └── evaluation/       # Retrieval experiments and evaluation
├── notebooks/            # Feature exploration and ablation experiments
├── app/                  # Demo interface
├── data/                 # Data manifests, local audio, and features
└── results/              # Experiment results and figures
```
