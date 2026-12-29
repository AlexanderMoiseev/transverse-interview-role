"""Adapter for the official VBx recipe and its matching ResNet101 backend.

Feature extraction follows BUT Speech@FIT's VBx/predict.py (Apache-2.0).
VB-HMM inference and PLDA utilities are imported from the upstream VBx repository.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.linalg import eigh
from scipy.signal import resample_poly
from scipy.spatial.distance import pdist
from scipy.special import softmax
from pyannote.core import Annotation, Segment, SlidingWindowFeature


class VBxBaseline:
    def __init__(self, model_dir: Path, threads: int = 2, device: str = "cpu", batch_size: int = 16):
        import h5py
        import onnxruntime as ort
        from VBx import features
        from VBx.VBx import VBx
        from VBx.diarization_lib import l2_norm, merge_adjacent_labels
        from VBx.kaldi_utils import read_plda

        self.features = features
        self.infer = VBx
        self.normalize = l2_norm
        self.merge_labels = merge_adjacent_labels
        self.window = features.povey_window(400)
        self.fbank = features.mel_fbank_mx(
            400, 16000, NUMCHANS=64, LOFREQ=20.0, HIFREQ=7600, htk_bug=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.encoder = ort.InferenceSession(str(model_dir / "nnet/final.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.encoder.get_inputs()[0].name
        self.device = device
        self.batch_size = batch_size
        self.torch_model = None
        if device == "mps":
            import torch
            from VBx.models.resnet import ResNet101

            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS is unavailable")
            model = ResNet101(feat_dim=64, embed_dim=256)
            state = torch.load(model_dir / "nnet/raw_81.pth", map_location="cpu")["state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or any(not key.startswith("metric.") for key in unexpected):
                raise RuntimeError(f"unexpected VBx checkpoint keys: {missing}, {unexpected}")
            self.torch_model = model.eval().to("mps")
        with h5py.File(model_dir / "transform.h5", "r") as handle:
            self.mean1, self.mean2, self.lda = (np.asarray(handle[k]) for k in ("mean1", "mean2", "lda"))
        self.plda_mean, transform, psi = read_plda(str(model_dir / "plda"))
        within = np.linalg.inv(transform.T @ transform)
        between = np.linalg.inv((transform.T / psi) @ transform)
        eigenvalues, wccn = eigh(between, within)
        self.plda_psi = eigenvalues[::-1]
        self.plda_transform = wccn.T[::-1]

    def extract(self, audio: Path, vad):
        """Use 1.44 s x-vector windows every 0.24 s within predicted speech."""
        signal, rate = sf.read(audio)
        if signal.ndim != 1 or rate not in (16000, 48000):
            raise ValueError("expected mono WAV at 16 or 48 kHz")
        if rate == 48000:
            signal = resample_poly(signal, 1, 3)
        np.random.seed(3)  # Upstream recipe's deterministic dither.
        signal = self.features.add_dither((signal * 2**15).astype(int))
        inputs, times = [], []
        for turn in vad:
            start = max(0, int(turn.start * 16000))
            stop = min(len(signal), int(turn.end * 16000))
            samples = signal[start:stop]
            if len(samples) <= 160:
                continue
            padded = np.r_[samples[119::-1], samples, samples[-1:-201:-1]]
            fbanks = self.features.fbank_htk(padded, self.window, 240, self.fbank,
                                            USEPOWER=True, ZMEANSOURCE=True)
            rows = self.features.cmvn_floating_kaldi(fbanks, 150, 149, norm_vars=False).astype(np.float32)
            offset = -24
            windows = []
            for offset in range(0, len(rows) - 144, 24):
                windows.append((offset, offset + 144, False))
            if len(rows) - offset - 24 >= 10:
                windows.append((offset + 24, len(rows), True))
            for left, right, last in windows:
                begin = round(start / 16000 + left / 100, 3)
                end = round(stop / 16000 if last else start / 16000 + right / 100, 3)
                if end > begin:
                    inputs.append(np.ascontiguousarray(rows[left:right].T))
                    times.append((begin, end))
        if len(inputs) < 2:
            raise ValueError("VBx needs at least two usable x-vectors")
        vectors = self.encode_windows(inputs)
        valid = np.isfinite(vectors).all(axis=1) & (np.linalg.norm(vectors, axis=1) > 0)
        if valid.sum() < 2:
            raise ValueError("VBx needs at least two finite x-vectors")
        return vectors[valid], np.asarray(times)[valid]

    def encode_windows(self, inputs):
        if self.torch_model is None:
            return np.stack([self.encoder.run(None, {self.input_name: data[None]})[0].reshape(-1)
                             for data in inputs])
        import torch
        from collections import defaultdict

        lengths = defaultdict(list)
        for index, data in enumerate(inputs):
            lengths[data.shape[1]].append(index)
        result = np.empty((len(inputs), 256), dtype=np.float32)
        with torch.inference_mode():
            for indices in lengths.values():
                for start in range(0, len(indices), self.batch_size):
                    batch = indices[start:start + self.batch_size]
                    data = torch.from_numpy(np.stack([inputs[i] for i in batch])).to("mps")
                    result[batch] = self.torch_model(data).cpu().numpy()
        return result

    def diarize(self, vectors, times, uri: str, *, fixed_count: bool = False):
        """Original VBx inference with exactly two initial AHC clusters."""
        x = self.normalize(self.normalize(vectors - self.mean1) @ self.lda - self.mean2)
        tree = linkage(pdist(x, metric="cosine"), method="average")
        initial = cut_tree(tree, n_clusters=2).ravel()
        gamma = softmax(np.eye(2)[initial] * 5.0, axis=1)
        fea = (x - self.plda_mean) @ self.plda_transform.T
        settings = {"epsilon": 1e-6, "loopProb": 0.99, "Fa": 0.3, "Fb": 17}
        if fixed_count:
            # The upstream prior update estimates the number of speakers and
            # may delete a state. For a known-K control keep uniform priors.
            priors = np.full(2, 0.5)
            posterior = gamma
            likelihoods = []
            for _ in range(40):
                posterior, _, history = self.infer(
                    fea, self.plda_psi, pi=priors.copy(), gamma=posterior, maxIters=1, **settings,
                )
                likelihoods.extend(history)
                if len(likelihoods) >= 2 and likelihoods[-1][0] - likelihoods[-2][0] < settings["epsilon"]:
                    break
        else:
            posterior, priors, likelihoods = self.infer(
                fea, self.plda_psi, pi=2, gamma=gamma, maxIters=40, **settings,
            )
        if not np.isfinite(posterior).all():
            raise RuntimeError("nonfinite VBx posterior")
        labels = posterior.argmax(axis=1)
        fallback = None
        if fixed_count and len(np.unique(labels)) != 2:
            labels = initial
            fallback = "VBx collapsed to one speaker; retained fixed-two AHC initialization"
        starts, ends, labels = self.merge_labels(times[:, 0].copy(), times[:, 1].copy(), labels)
        hypothesis = Annotation(uri=uri)
        for start, end, label in zip(starts, ends, labels):
            if end > start:
                hypothesis[Segment(float(start), float(end))] = f"SPEAKER_{label:02d}"
        return hypothesis.support(), {"iterations": len(likelihoods), "priors": priors.tolist(),
                                       "xvectors": len(vectors), "fixed_count": fixed_count,
                                       "fallback_reason": fallback}


def restore_overlap(hypothesis, native_discrete):
    """Use Pyannote's predicted activity count with the exclusive VBx identities."""
    from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization

    turns = list(hypothesis.itertracks(yield_label=True))
    if not turns:
        raise ValueError("cannot reconstruct from an empty VBx hypothesis")
    frames = native_discrete.sliding_window
    times = frames.start + np.arange(len(native_discrete.data)) * frames.step + frames.duration / 2
    boundaries = np.array([[segment.start, segment.end] for segment, _, _ in turns])
    labels = np.array([int(label.rsplit("_", 1)[-1]) for _, _, label in turns])
    count = native_discrete.data.sum(axis=1).astype(int)
    active = np.flatnonzero(count > 0)
    binary = np.zeros((len(count), 2), dtype=np.int8)
    # Assign singly active frames to their containing or closest VBx interval.
    # Short speech fragments omitted by the native recipe use nearest time.
    distance = np.maximum(boundaries[:, 0] - times[active, None], 0.0)
    distance += np.maximum(times[active, None] - boundaries[:, 1], 0.0)
    binary[active, labels[distance.argmin(axis=1)]] = 1
    binary[count == 2] = 1
    result = SpeakerDiarization.to_annotation(SlidingWindowFeature(binary, frames))
    result.uri = hypothesis.uri
    return result.rename_labels({label: f"SPEAKER_{int(label):02d}" for label in range(2)})
