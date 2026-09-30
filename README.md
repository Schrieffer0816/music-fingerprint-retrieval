# Cross-Instrument Music Fingerprint Retrieval System

This project explores cross-instrument music retrieval using classical music information retrieval methods. Its goal is to compare a performance excerpt with a reference recording library and return the closest musical works with a match decision. The initial case study uses Pachelbel's *Canon in D major*, with piano recordings as the reference library and a cross-instrument performance audio as the query.

## Motivation

When a piano piece is arranged for guitar, its timbre, tempo, and expression can change, yet listeners may still recognize the work. Can a computer identify that connection across instruments?

Inspired by the idea of audio matching associated with Content ID, this project focuses on different performances of the same work, rather than matching the same recording. It is not a reproduction of Content ID or its internal algorithms.

## Project Goals

The design accepts performance audio excerpts as queries. For a video-based demonstration, retrieval operates on the extracted audio.

The intended outputs are:

- A ranking of candidate works, reference recordings, and matching evidence.
- A match decision that allows uncertain or unmatched results.
- Feature visualizations and a demonstration interface to present the retrieval process.

Ranking answers which work in the library is closest; a separate verification step assesses whether the evidence supports a same-work match. These are design goals, with effectiveness to be established experimentally.

## Approach

The first retrieval baseline uses constant-Q transform (CQT) features, Chroma, and dynamic time warping (DTW) to compare 10-second segments and rank works. Full-recording subsequence DTW and Delta Chroma, which describes how Chroma changes over time, are also being tested for longer queries.

Comparison experiments will examine the contribution and limitations of these methods, including their ability to handle differences in instrument, tempo, and performance.

## Data

MusicNet provides the reference recordings. MAESTRO piano and GAPS guitar recordings provide evaluation queries, including same-work and out-of-library examples. The reference library includes piano and other instrumental ensembles.

The repository does not distribute original dataset audio. Source recordings must be used under their respective licenses.

## Local Demo

Install the project dependencies with `python -m pip install -r requirements.txt`, then run `python app/demo.py` and open `http://127.0.0.1:7860`. The demo needs the local MusicNet recordings and the precomputed full-reference features.

Upload audio that is at least 5 seconds long. The page shows the five closest reference recordings, each estimated matching interval, and players for the query and five reference excerpts. Longer audio can take more time to search. The page does not decide whether the recordings are the same work; results outside the tested 30-second query length need extra checking.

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
