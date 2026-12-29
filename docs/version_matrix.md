# Dependency matrix

`requirements.txt` lists the main Python dependencies and applies the constraints in `requirements.lock.txt`. The lock file lists direct and transitive dependencies for Python 3.10, including platform-specific conditions.

The optional semantic role extension uses `requirements-semantic.txt` with Transformers 4.36.2, tokenizers 0.15.0 and safetensors 0.4.1, plus the main lock constraints. The BART MNLI model uses repository revision `d7645e1`. Additional dependencies for VBx are listed in `requirements-vbx.txt`.

| Component | Version | Purpose |
|---|---:|---|
| Python | 3.10.13 | Application runtime |
| pyannote.audio | 3.1.1 | Speaker segmentation and diarization pipeline |
| pyannote model | speaker-diarization-3.1 | Fixed or automatically estimated speaker count |
| PyTorch | 2.1.2 | Neural model inference |
| torchaudio | 2.1.2 | Audio processing, matched to PyTorch |
| NumPy | 1.26.2 | Numerical operations |
| SciPy | 1.11.4 | Numerical algorithms, signal processing and statistics |
| pyannote.metrics | 3.2.1 | Diarization evaluation |
| jiwer | 3.0.3 | WER/MER/WIL scoring |
| openai-whisper | 20231117 | Whisper speech recognition |
| DeepFilterNet | 0.5.6 | DeepFilterNet3 speech enhancement |
| PyYAML | 6.0.1 | Configuration |
| pytest | 7.4.3 | Tests |
| Ruby | 3.2.2 | Optional orchestration runtime |
| Sidekiq | 7.2.0 | Optional background jobs |
| redis gem | 5.0.8 | Optional Ruby Redis client |
