# Architecture

```text
WAV → pyannote 3.1.1: segmentation + WeSpeaker embedding + frame speaker count
                                │
                     ┌──────────┴───────────┐
                     │                      │
              native clustering      Transverse fixed K=2
                     │               farthest seed pair
                     │               weighted cosine updates
                     │               local track assignment
                     │                      │
                     └──── shared frame count ────┘
                         │                  │
                      A: first          C: first speaker
                       speaker         D: weighted roles
```

B runs the native baseline on separately enhanced audio (DeepFilterNet3). Whisper large-v2 remains a separate ASR component.

## Segmentation and embeddings

`TransverseInterviewPipeline` executes the pyannote pipeline and captures its completed `segmentation`, `embeddings`, `speaker_counting`, and `discrete_diarization` artifacts. For interviews with two known participants it receives `num_speakers=2`. In automatic mode the parameter is omitted, and the number of distinct labels in the native pyannote output becomes Transverse's K for that recording. Pyannote 3.1.1 supplies local binary activity of shape `(chunks, frames, local_speakers)` and the internal masked speaker embeddings of shape `(chunks, local_speakers, dimension)`. The same embedding represents a local track's active speech within a window, potentially spanning multiple disjoint speech intervals. Its duration is the number of active frames times the segmentation frame step. Reusing these artifacts avoids additional embedding extraction and preserves common input data across clustering methods.

The clustering core normalizes vectors, chooses the exact farthest pair from tracks with at least one second of activity, then assigns vectors by cosine similarity and updates centroids using duration weights. The seed search is quadratic in the number of eligible tracks, implemented with bounded-size matrix blocks. Each centroid iteration is linear in the number of tracks for a fixed K and embedding dimension. A fallback is reported when there is insufficient valid seed evidence. Seed and centroid fitting excludes missing/nonfinite/zero embeddings. Active tracks with no valid embedding still participate in local assignment and frame reconstruction.

## Overlap and activity invariants

The local track assignment uses the frame activity mask to require separate identities only for co-active local tracks. It searches the possible assignments, minimizing overlap collisions and then maximizing duration-weighted centroid similarity. Disjoint tracks may share a global identity. The pyannote reconstruction assigns the prescribed number of global labels to each frame, preserving two labels when the common count is two. The adapter compares discrete frame counts and continuous activity profiles across both branches. Both branches use zero gap filling for the comparison. This preserves total speaker activity, including overlap, so the benchmark checks FA and Miss equality.

When a local embedding is unusable, aligned single-speaker activity in overlapping windows votes for a global identity. Only windows with usable embeddings contribute votes. Unresolved tracks retain their activity, with reconstruction ties resolved in a stable centroid order. The first-speaker heuristic considers only reconstructed frames supported by a usable embedding or a recovered identity.

The standalone explicit-embedding interface also constrains simultaneously active records marked as overlap. For K=2 the constraint graph is two-colored and each component is oriented by weighted centroid similarity. Impossible constraints are reported. Independent same-speaker fragments are merged before computing role statistics, including fragments that overlap other speakers.

## First-entry weight and recording context

The weighted role models accept a recording context of `full` or `excerpt`. Full interviews use the provided weights. Excerpts set the effective first-entry weight to zero because the beginning of the excerpt may be in the middle of a conversation. The five other feature weights remain as supplied. Full-interview score ties retain the first-entry tie breaker; excerpt ties use deterministic speaker-label order. The caller specifies the context, and evaluation manifests can derive it from a positive source offset. The first-speaker baseline remains a separate comparison method.

## Multi-speaker recordings

`multi_speaker.py` extends the core to K>=3 using farthest-point seed selection after the initial farthest pair. The same pyannote artifact adapter reconstructs the requested number of identities. A fixed K is an assumption, and output labels require enough distinct acoustic evidence.

`roles/panel_role_model.py` supports the scenario with one candidate and two or more interviewers. For each candidate hypothesis, the pairwise score treats every other speaker as an interviewer and the hypothesized candidate as the second speaker. The mean of those scores ranks the hypotheses, and the highest-scoring speaker receives the candidate role. The remaining speakers receive the interviewer role. Ties favor the later first turn in full-interview mode. Equal weights are the panel default, and explicit weights are accepted. Panel performance requires its own labeled evaluation corpus.

## Optional semantic role attribution

`roles/semantic_role_model.py` aligns timestamped words with speaker turns by maximum temporal overlap, excluding ambiguous ties. The BART MNLI zero-shot classifier distinguishes questions, information requests, statements, comments, acknowledgements and conversation management, then classifies probable question/reply pairs. Replies must follow a question or information request from another speaker, before the next request and within the configurable response gap (default 15 s). Only the first confident answer is counted for each request. The normalized combined question/request proportion favors the interviewer and normalized answer proportion favors the candidate. The mode combines these two features with the six-feature structural score and reuses the global candidate ranking. Distributions of all dialogue acts are included in the semantic output. The structural model defaults to a 3-second short-turn threshold. The A–D benchmark defaults to 2 seconds. The optional English-language semantic extension requires its own calibration and evaluation.

For each speaker pair, the directional score divides the difference between confirmed exchange counts by their sum. A pair with only one unanswered question and no other question/answer evidence keeps its structural score.

## Benchmark and runtime

`metrics/benchmark.py` computes metrics from annotations produced by A–D. It uses DER's collar-aware optimal mapping to evaluate correctly attributed reference speech, aggregates raw durations and identity-level TP/FP/FN, and bootstraps paired sessions. A/C/D compare identical segmentation artifacts; C/D compare identical speaker assignments. It loads desired metrics from a separate target file and never uses these values to determine assignments or fit weights.

`pipeline_runtime_ms` in each benchmark row sums the measured stages attributed to that configuration. Shared inference is measured once for A/C/D. The comparison orchestration also performs native clustering to capture the baseline, so the actual wall-clock time for the combined run includes that work. The command-line diarizer reports that combined elapsed stage sum. `scoring_elapsed_ms` only measures metric computation.
