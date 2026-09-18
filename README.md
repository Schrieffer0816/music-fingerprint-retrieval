# Cross-Instrument Music Fingerprint Retrieval System

This project explores cross-instrument music retrieval using classical music information retrieval methods. Its goal is to compare a performance excerpt with a reference recording library and return the closest musical works with a match decision. The initial case study uses Beethoven's *Moonlight Sonata*, with piano recordings as the reference library and a cross-instrument performance audio as the query.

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

The planned pipeline uses the constant-Q transform (CQT) and Chroma features to represent pitch-related information, screens reference candidates, and compares audio segments using standard dynamic time warping (DTW). Segment matches are then combined into a work-level ranking.

Comparison experiments will examine the contribution and limitations of these methods, including their ability to handle differences in instrument, tempo, and performance.

## Data

The planned data setup combines a MusicNet reference library with external recordings of cross-instrument arrangements of the same works as queries. MusicNet provides piano references for the initial case study, while the library also includes other instrumental ensembles. External recordings will broaden evaluation coverage.

The repository does not distribute original dataset audio. Source recordings must be used under their respective licenses.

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
│   └── evaluation/       # Coarse-screening evaluation
├── notebooks/            # Feature exploration and ablation experiments
├── app/                  # Demo interface
├── data/                 # Data manifests, local audio, and features
└── results/              # Experiment results and figures
```
