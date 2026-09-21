# Feature extraction timing comparison

The timing benchmark compares the current CQT→Chroma and STFT→Chroma
pipelines on exactly the same audio segments.

Run it from the project root:

```bash
python scripts/evaluation/e01_chroma_source/benchmark_extraction.py \
  --output-dir results/runs/e1_feature_extraction_timing_v1
```

The benchmark uses the medium segment manifest, 114 source tracks, and 4,688
complete non-overlapping 10-second segments. Audio is converted to mono and
resampled to 22,050 Hz. Both methods use hop length 512 and produce a 12×431
Chroma matrix for every segment.

To make output size comparable, both methods save only the same fields in each
compressed NPZ file: the Chroma matrix, segment ID, sample rate, hop length,
and representation name. The full CQT or STFT matrix is not saved. The index
CSV also uses the same columns for both methods.

## Results

The following values are from one complete run. CQT was run first and STFT was
run second in the same process. The extraction functions were warmed up before
timing.

| Measurement | CQT→Chroma | STFT→Chroma |
| --- | ---: | ---: |
| Audio reading and segmentation | 25.330 s | 25.673 s |
| Chroma feature calculation | 114.214 s | 124.657 s |
| Feature-file writing | 8.127 s | 8.125 s |
| Index CSV writing | 0.020 s | 0.021 s |
| Total file-writing time | 8.148 s | 8.146 s |
| Total wall time | 147.893 s | 158.745 s |
| Compressed NPZ files | 91,339,799 bytes | 90,949,197 bytes |
| Index CSV | 652,687 bytes | 657,375 bytes |
| Total output | 91,992,486 bytes | 91,606,572 bytes |

On this run, STFT→Chroma needed about 10.4 seconds more feature-calculation
time and 10.9 seconds more total wall time, or about 7.3% more total time. The
two output sets were almost the same size; STFT→Chroma was about 0.42% smaller.
The small size difference mainly comes from the Chroma values and the one-word
representation field, not from saving a different feature matrix.

The output summary is saved at
`results/runs/e1_feature_extraction_timing_v1/summary.csv`. The generated
feature directories are local reproducible outputs and are ignored by Git.

These are single-run wall-clock measurements. Operating-system file caching,
background load, and the fixed CQT-first order can affect the exact times. The
result supports the current dataset comparison; it is not a hardware
independent speed benchmark.
