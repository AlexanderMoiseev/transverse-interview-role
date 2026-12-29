# Transverse Interview Role

Speech processing service for interview diarization and participant role attribution. Transverse supports fixed or automatically estimated speaker counts, two-speaker and multi-speaker clustering, weighted structural role attribution, optional semantic analysis, speech enhancement and transcription.

The [20-interview CORAAL evaluation](logs/test_20_coraal/README.md) compares Pyannote 3.1, Transverse V2, Sortformer v2, DiariZen v2 and VBx. The [34-excerpt experiment summary](logs/summary.md) covers Pyannote 3.1, Transverse V1/V2, VBx and spectral clustering before and after DFN3.

The code in this repository was reconstructed in December 2026 and tested on new CORAAL recordings. The original recordings of the 2023 experiment are no longer available.

## Supported environment

The supported Python runtime is 3.10.13. The main stack is pyannote.audio 3.1.1 (`pyannote/speaker-diarization-3.1`), Torch/Torchaudio 2.1.2, NumPy 1.26.2, SciPy 1.11.4, Whisper 20231117 (`large-v2`), DeepFilterNet 0.5.6 and pyannote.metrics 3.2.1. See [version matrix](docs/version_matrix.md).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Accept the Hugging Face conditions for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`, then set `HF_TOKEN` in the environment. Whisper needs FFmpeg. Model downloads and inference require adequate disk space and memory.

## Two-party interview (main mode)

```bash
python -m scripts.diarize interview.wav --num-speakers 2 --output result.json
```

This invokes pyannote once, captures the segmentation, internal WeSpeaker embeddings and frame-level speaker count, and uses those shared artifacts for Transverse clustering. K=2, the seed pair maximizes cosine distance among local speech tracks with at least one second of activity, and the iterative centroid updates are weighted by active speech duration. The final mapping preserves two simultaneous speaker labels and checks activity alignment against the baseline. The result includes anonymous speaker segments and the first-speaker role assignment, along with actual execution timings. If a recording lacks sufficient seed evidence, the baseline output is returned with an explicit `fallback_reason`.

Tracks without usable embeddings can recover a speaker identity from aligned single-speaker frames in overlapping windows. The first-speaker heuristic for Transverse uses the earliest reconstructed frame with an embedding or a recovered identity. The diarization output records this identity in `first_supported_speaker`.

### Experimental two-speaker clustering

V1 remains the default. Explicitly request V2 with two known speakers. The clustering benchmark reuses a single pyannote inference per WAV for the baseline, V1, four individual changes and V2. It requires the usual interview manifest and skips transcription, role attribution and denoising.

```bash
python -m scripts.diarize interview.wav --num-speakers 2 --clustering v2 --output v2.json
python -m scripts.benchmark_clustering manifest.json --output clustering.json
```

Both `scripts.diarize` and `scripts.benchmark` accept `--clustering v1`, `two_stage`, `robust_seeds`, `purity`, `confidence` or `v2`. See the [method, limits and CORAAL pilot](logs/clustering_v2/README.md) and the [paired results](logs/clustering_v2/summary.csv).

### Review experiment with role assignment on fixed clusters

The [34-excerpt structural role report](logs/interview_roles/structural_results.md) compares the first-speaker heuristic and the weighted role model at 2 s and 3 s short-turn thresholds. Run the following commands separately for each split, with distinct output directories. The first command prepares predictions from WAV files. Skip it when reusing your own diarization predictions.

```bash
python -m scripts.prepare_interview_benchmark manifest.json --output predictions
python -m scripts.benchmark_interview_roles manifest.json --predictions predictions --output results
```

The scorer reads one RTTM per clustering and audio condition. Reference speaker intervals are evaluated separately as a diagnostic control. The structural benchmark requires only diarization predictions, with no transcription or semantic model.

The scorer respects session recording context. To reproduce the original structural six-feature scores on the archived excerpts, pass `--recording-context full`. For the revised excerpt policy pass `--recording-context excerpt`. Both policies use the same cached predictions.

The [external baselines report](logs/external_baselines/README.md) adds fixed-two spectral clustering and the official VBx backend, including a known-speaker-count control. The experiments compare each diarization with both structural role assignment and the first-speaker heuristic on raw and DFN3 audio. The report lists the VBx revision used, aggregate metrics and commands for reproducing the comparison.

To use the improved six-feature role model, supply calibrated nonnegative weights.

```bash
python -m scripts.diarize interview.wav --num-speakers 2 --weights-json role_weights.json --output result.json
```

`examples/demo_role_weights.json` contains illustrative values for demonstrations.

The pilot weights are in `config/role_weights_voxconverse_3s.json`. The matching
two-second profile is `config/role_weights_voxconverse_2s.json`. Both profiles use
positive weights for all six features. The seven VoxConverse recordings listed
in the profiles are the documented part of a larger calibration set.

```bash
python -m scripts.diarize interview.wav --num-speakers 2 --weights-json config/role_weights_voxconverse_3s.json --output result.json
```

The weighted role models default to a short-turn threshold of 3 seconds, with the median turn-duration feature retained. Use `--short-turn-threshold 2` for the alternative two-second profile. The role scorer merges same-speaker turns across pauses of at most 0.25 seconds if another speaker does not occupy the gap (`--turn-merge-gap`). Speech share is computed from actual active intervals. First-entry differences are normalized by the relative delay and clipped at 3 seconds, so leading silence does not affect the decision.

Use `--recording-context full` (the default) for complete interviews with their original beginning. Use `--recording-context excerpt` for an interior excerpt or when the original beginning is missing. The latter sets the effective weight of `first_turn_position` to zero, leaving the remaining five weights as supplied. An exact score tie in an excerpt is resolved by sorted speaker labels. The result records the context and effective structural weights. The same option works with `scripts.assign_roles`, which also reads the context from the input JSON.

```bash
python -m scripts.diarize excerpt.wav --num-speakers 2 --weights-json config/role_weights_voxconverse_3s.json --recording-context excerpt --output excerpt.json
```

Set the context using recording metadata. The structural part of the panel and BART models uses the same rule. Calling the two-speaker role model without weights selects the simple first-speaker baseline.

## Automatic speaker count

When the participant count is unknown, omit the `--num-speakers` option:

```bash
python -m scripts.diarize interview.wav --output result.json
```

Pyannote runs its native speaker-count estimation. Transverse uses the number of distinct speaker labels in the native result as its K and reuses the captured segmentation, speaker embeddings and frame count. With K=2 it selects the two-speaker clusterer, and with K>=3 it selects the multi-speaker clusterer and panel role attribution. A recording with fewer than two detected speakers retains the native result. The output reports the count mode, requested count, native estimate and final detected speaker count. The A–D benchmark explicitly uses two speakers.

## More than two speakers

```bash
python -m scripts.diarize meeting.wav --num-speakers 3 --output meeting.json
```

The optional `MultiSpeakerTransverseClusterer` in `speech_service/diarization/multi_speaker.py` generalizes the seed selection. It first chooses the most distant pair and then adds the vector farthest from its nearest existing seed, until K seeds are selected. It uses the same duration-weighted centroid iteration and pyannote frame reconstruction. The requested number of participants is supplied explicitly.

For three or more detected speakers, `speech_service/roles/panel_role_model.py` assumes one candidate and multiple interviewers. It compares each possible candidate with every other speaker using the same six-feature pairwise score and selects the highest mean candidate score. The remaining speakers receive the interviewer role. The panel mode uses equal feature weights by default, or caller-supplied weights via `--weights-json`. The panel mode requires its own labeled evaluation corpus. To inspect individual candidate scores from existing clustered segments, use `python -m scripts.assign_roles meeting.json`.

## Optional semantic role attribution (English)

Install the optional Transformers dependencies into the main environment and enable semantic roles.

```bash
python -m pip install -r requirements-semantic.txt
python -m scripts.diarize meeting.wav --num-speakers 3 --semantic-roles --output meeting.json
```

The mode uses Whisper large-v2 word timestamps, aligns words with the diarized speaker turns, and classifies dialogue acts using `facebook/bart-large-mnli`. It distinguishes questions, information requests, statements, comments, acknowledgements and conversation management, and identifies probable answers in context. Short within-speaker pauses are merged for text classification, and explicit question punctuation and information requests supplement the classifier. The six-feature structural score is normalized by the sum of its weights. Dialogue acts are classified sentence by sentence, so a turn can both answer a prior question and ask a new one. Sparse question and answer rates are normalized against a 0.25 rate floor and acoustic turn counts, reducing the effect of isolated acts. The semantic score combines question and answer proportions with the direction of confirmed question-and-answer exchanges, giving repeated exchanges more influence than isolated acts. The semantic contribution is reduced when fewer than half of either speaker’s acoustic turns yield distinct classified text turns. Every possible candidate is scored against the other speakers, and the best candidate is selected globally. The output includes dialogue-act counts, confirmed questions directed to each speaker, transcript coverage, candidate scores and the margin between the two leading scores. The model runs locally on CPU and is downloaded on first use. With overlapping speech, ambiguous word assignments are excluded. When text is missing for a speaker, comparisons involving that speaker use the structural features. The overall semantic weight defaults to 1.0 (`--semantic-weight`), and the structural weights can be supplied via `--weights-json`. These settings require their own evaluation.

Existing Whisper output can be reused without repeating transcription:

```bash
python -m scripts.transcribe meeting.wav --word-timestamps > transcript.json
python -m scripts.assign_roles meeting.json --transcript-json transcript.json
```

`--transcript-json` is also accepted by `scripts.diarize`. The result includes candidate scores, semantic feature counts and separate transcription timing. The structural benchmark runs independently of this optional semantic extension.

To compare heuristic, structural and semantic role attribution on the same
cached speaker hypotheses, extend a benchmark manifest by adding
`transcript_json` (Whisper word timestamps) and named `hypotheses` (RTTM paths)
to each session, for example:

```json
{
  "transcript_json": "transcripts/interview-01.json",
  "hypotheses": {
    "pyannote": "predictions/interview-01-pyannote.rttm",
    "transverse": "predictions/interview-01-transverse.rttm"
  }
}
```

```bash
python -m scripts.benchmark_roles corpus/manifest.json --weights-json role_weights.json --output role_report.json
```

The report measures conditional role accuracy, role macro-F1, diarization
metrics and role-assignment time with the cached transcription. Each named
hypothesis is evaluated on the same sessions, and role assignment does not
rerun speech segmentation or clustering.
For hypotheses with a supported first speaker, include the session field
`"first_supported_speakers": {"transverse": "SPEAKER_01"}` to reproduce the
first-speaker decision from the original diarization.

## Benchmark with real reference data

Create a manifest following `examples/benchmark_manifest.json`. Each session needs an actual WAV/audio file, RTTM with the two reference identities, the identity-to-role mapping, and the recording condition. Paths are relative to the manifest. Optional `reference_uri` selects one recording in a multi-recording RTTM; optional `duration_sec` specifies the evaluation extent. Set `recording_context` to `full` or `excerpt` per session. A positive `source_offset_sec` defaults to `excerpt`; sessions without either field default to `full`.

With previously calibrated weights:

```bash
python -m scripts.benchmark corpus/manifest.json --weights-json role_weights.json --output report.json
```

To choose weights by grid search using a separate labeled development manifest:

```bash
python -m scripts.benchmark corpus/manifest.json --tune-manifest development/manifest.json --output report.json
```

For development and evaluation manifests with existing Pyannote and Transverse
RTTM hypotheses, the structural weights can also be calibrated without rerunning
diarization or transcription. The optional guest-start augmentation crops the
development annotations at the first sustained guest turn. The script reports
group-held-out development predictions and evaluates the resulting weights on the
separate evaluation recordings.

```bash
python -m scripts.calibrate_roles development/manifest.json corpus/manifest.json --baseline-weights examples/demo_role_weights.json --augment-guest-start --weights-output calibrated_weights.json --output calibration_report.json
```

The runner calculates A (pyannote + heuristic), B (DFN3 + pyannote + heuristic), C (custom clustering + heuristic), and D (custom clustering + weighted roles). It scores pooled and per-condition DER components, conditional role accuracy, identity macro-F1, paired bootstrap intervals, Wilcoxon/sign tests, McNemar, TOST and Holm-adjusted primary p-values. The JSON includes measured session metrics, timing fields and any baseline fallback. C and D share exactly the same diarization hypothesis. A/C/D use shared segmentation, and the runner checks FA and Miss invariance per session. The 0.05 percentage-point threshold for near-equal file confusion is configurable via `--near-equal-pp`.

The A–D benchmark defaults to a 2-second short-turn threshold. To evaluate the 3-second profile, pass `--short-turn-threshold 3`. Both weight tuning and evaluation use the supplied value.

Target comparisons are optional. Use `--targets path/to/targets.json` to include a desired metric profile and differences from the measured values. Tune weights exclusively on development sessions, and ensure participant identities are disjoint as well as session IDs/audio paths.

## Optional language processing integration

Adaptive Chunking and Segment-level LID can run in a separate Python package. The role-attribution pipeline uses speaker segmentation and turn statistics independently of that package. An optional entry point accepts an installed external implementation as `module:function`.

```bash
python -m scripts.language_processing interview.wav --provider your_package:analyze_audio --output language.json
```

Replace `your_package:analyze_audio` with an actual importable callable. It must accept an audio path (string) and return a JSON-serializable dictionary containing `adaptive_chunks` and `language_segments` lists. The external implementation is responsible for shared VAD, Whisper language probabilities, language switches and boundary refinement. It can also return `vad_chunks` and other metadata. Its intervals should use seconds on the original recording timeline so they can be aligned with the diarization results. The provider and its dependencies are installed separately when available.

## Other commands

```bash
python -m scripts.cluster_embeddings examples/segment_embeddings.json --output /tmp/clustered.json
python -m scripts.assign_roles /tmp/clustered.json
python -m scripts.diarize_baseline interview.wav --num-speakers 2
python -m scripts.transcribe interview.wav --language en
python -m pytest -q
```

Optional Ruby orchestration invokes Python modules via `python -m`, with the project root as working directory. See [architecture](docs/architecture.md) and the [component reference](docs/components.md).
