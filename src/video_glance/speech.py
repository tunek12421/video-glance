"""Speech to text with faster-whisper (Whisper running locally), with word timestamps."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .media import SPEECH_HZ, fingerprint, load_audio, log, threads

MIN_FREE_VRAM_MB = 1500   # Whisper small in float16 needs about this much; with less free, use the CPU


def _gpu_memory_free_mb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10)
        return int(r.stdout.split()[0]) if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _load_cuda_libraries() -> bool:
    """CTranslate2 needs cuBLAS and cuDNN. If they come from pip (nvidia-cublas-cu12, nvidia-cudnn-cu12), load them so
    the library finds them. Returns False when there is no CUDA device or the libraries are missing."""
    try:
        import ctranslate2
        if not ctranslate2.get_cuda_device_count():
            return False
    except Exception:
        return False
    try:
        import ctypes
        import glob
        import nvidia
        base = list(nvidia.__path__)[0]
        for lib in [base + "/cublas/lib/libcublasLt.so.12", base + "/cublas/lib/libcublas.so.12"] + sorted(glob.glob(base + "/cudnn/lib/libcudnn*.so.9")):
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass       # maybe the system already has them: loading the model will tell
    return True


def wants_gpu(device: str) -> bool:
    """`auto`: GPU only if CTranslate2 sees one and it has enough free memory (a render may be using it)."""
    if device == "cpu":
        return False
    if device == "cuda":
        return True
    free = _gpu_memory_free_mb()
    return free is not None and free >= MIN_FREE_VRAM_MB and _load_cuda_libraries()


def load_model(name: str, device: str):
    """(model, description). GPU in float16 when wanted and possible, else CPU in int8."""
    from faster_whisper import WhisperModel
    if wants_gpu(device):
        _load_cuda_libraries()
        try:
            return WhisperModel(name, device="cuda", compute_type="float16"), f"Whisper {name} (GPU)"
        except Exception as e:
            if device == "cuda":
                raise
            log(f"speech: GPU not usable ({str(e)[:80]}), using the CPU")
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads()), f"Whisper {name} (CPU)"


def transcribe(video, start: float, end: float, cache: Path, language: str | None = None, model: str = "small",
               device: str = "auto"):
    """Words [{t, start, end, confidence}] of the span, in seconds of the video, and a description of where they came from."""
    f = cache / f"speech-{fingerprint(video, start, end, model, language or 'auto')}.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["words"], d["source"] + " (cached)"
    x = load_audio(video, start, end - start, SPEECH_HZ)
    words = []
    m, source = load_model(model, device)
    if len(x) >= SPEECH_HZ * 0.3:
        segments, _ = m.transcribe(np.ascontiguousarray(x, dtype=np.float32), language=language, word_timestamps=True,
                                   vad_filter=True, beam_size=5)
        words = [{"t": w.word.strip(), "start": round(start + float(w.start), 3), "end": round(start + float(w.end), 3),
                  "confidence": round(float(w.probability), 2)} for s in segments for w in (s.words or [])]
    f.write_text(json.dumps({"words": words, "source": source}, ensure_ascii=False), encoding="utf-8")
    return words, source
