# Project components

| Functionality | Implementation |
| --- | --- |
| Fixed two-speaker formulation | `TransverseInterviewPipeline(num_speakers=2)`, `Pyannote31Diarizer(num_speakers=2)` |
| Shared segmentation and WeSpeaker embeddings | `PyannoteArtifactCollector`, `TransverseInterviewPipeline.compare` |
| Farthest seed pair, minimum 1 s speech, cosine distance | `farthest_seed_pair`, `_farthest_pair`, `TwoSpeakerTransverseClusterer.fit_embeddings` |
| Duration-weighted normalized centroids, maximum 10 iterations | `_fit_vectors`, `duration_weighted_centroid` |
| Both identities during overlap | `assign_local_tracks`, pyannote frame reconstruction, `_overlap_groups` for explicit segments |
| Baseline role heuristic | `assign_first_speaker_roles` |
| Six structural role features | `compute_role_features`, `assign_weighted_roles` |
| Grid search on a separate development set | `tune_weights`, `scripts/benchmark.py --tune-manifest` |
| DER with collar 0.25, overlap included | `score_der` |
| Conditional role accuracy and identity macro-F1 | `score_roles`, `pooled` |
| Configurations A–D, common segmentation and pairwise statistics | `evaluate_sessions`, `paired_diagnostics`, `build_report` |
| WER, Whisper large-v2 and DeepFilterNet3 | `metrics/wer.py`, `asr/whisper.py`, `audio/deepfilternet.py` |
| Optional more than two speakers (extension) | `MultiSpeakerTransverseClusterer`, `assign_panel_roles`, `scripts/diarize.py --num-speakers` |

The caller supplies a development manifest for calibration or an existing weight profile. See the root README for setup and evaluation commands.
