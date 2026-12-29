# Two-speaker clustering on CORAAL

[Summary CSV](summary.csv) gives pooled percentages. All comparisons use two known speakers, the same segmentation, WeSpeaker vectors and frame counts. No role predictions, Whisper text or reference labels enter clustering.

## Variants

- V1 fits duration-weighted spherical k-means to all valid tracks. Seeds require at least 1 s of activity. The iteration cap is 10.
- `two_stage` fits only on tracks with at least 2 s of usable speech and assigns the others afterwards. A track covers a local speaker in a sliding window. Its speech may be discontinuous.
- `robust_seeds` averages each eligible seed with up to two neighbors above or at cosine similarity 0.5. It uses the most distant pair of supported averages. Overlapping windows can provide correlated evidence.
- `purity` requires overlap-free seeds and weights centroid updates by solo seconds. With `two_stage`, the 2 s cutoff applies to solo speech.
- `confidence` multiplies weights by half the absolute gap between the two initial cosine scores, clipped to [0.05, 1]. The gap is fixed during fitting and has no probabilistic calibration.
- V2 combines all four changes. After fitting on a restricted subset, we check the fit on all tracks with positive weight. When the two centers are at least as similar to each other as the weighted mean similarity to the nearest center, retry with V1. Too few seed tracks or indistinguishable seed neighborhoods also trigger a V1 retry. Reports distinguish this from a fallback to pyannote. All variants use the same overlap handling after fitting.

## Data and protocol

Tyler Kendall and Charlie Farrington (2023), [CORAAL 2023.06](https://doi.org/10.7264/1ad5-6t35), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). One 120 s mono 16 kHz excerpt per English sociolinguistic interview. The original speaker time annotations were clipped to the excerpts, with non-speech entries removed, and converted to RTTM. This is a pilot on sociolinguistic interviews. Generalization to job interviews is untested.

The 24 previously examined excerpts (48 minutes) were used for development, including the check for excessively similar centers after an error on interview_14. V2 retried V1 on interview_13 and interview_14. The 10 new excerpts (20 minutes, 9 DTA and 1 PRV, five interviewer IDs) have disjoint guest and interviewer IDs from development. We selected the first qualifying interval after 90 s with at least 5 s per participant and four speaker changes, alternating the requested first speaker. IDs like interview_01 are local to each split. No parameters were adjusted after scoring the holdout.

Scoring uses pyannote.metrics with a 0.25 s collar, including overlap, directly on the in-memory predictions. The earlier pilot scored millisecond-rounded RTTM files. For these runs WeSpeaker used the Mac GPU for the shared convolutional features, computing identical input windows once before pooling each mask. The pyannote and V1 RTTM outputs matched all 24 previous files after serialization. The standard CLI uses the installed pyannote backend. Small numeric differences can arise from rounding or device choice.

FA and Miss remained constant within each split. On the holdout V2 reduced confused speech from 2.945 to 2.702 s compared with V1. One recording improved, seven tied and two regressed. The 95% paired bootstrap interval for DER change crosses zero. Each draw resamples whole sessions (12,000 draws, seed 2023). Repeated interviewers and the small sample limit inference. The best individual variant differed across splits. V1 remains the default.

Run `python -m scripts.benchmark_clustering manifest.json --output result.json` for each split. WAV and RTTM files are kept outside Git.
