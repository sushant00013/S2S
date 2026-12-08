import numpy as np
from faster_whisper import WhisperModel

_model = None


def _get_model(model_size="small", device="cpu", compute_type="int8"):
    global _model
    if _model is None:
        _model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _model


def transcribe_segments(
    wav: np.ndarray,
    segments,
    sr: int = 16000,
    language=None,
    model_size="small",
    device="cpu",
    compute_type="int8",
):
    """Har (start, end) segment ka text nikalta hai.

    language=None ka matlab Whisper khud pehchanega. Khasi/Garo ke liye
    abhi koi sahi language code nahi hai, isliye skeleton mein placeholder use hoga.
    Returns: [text, text, ...] (segments ke order mein)
    """
    model = _get_model(model_size, device, compute_type)
    texts = []
    for start, end in segments:
        chunk = wav[int(start * sr): int(end * sr)]
        out, _ = model.transcribe(chunk, language=language, beam_size=5, vad_filter=False)
        texts.append(" ".join(s.text.strip() for s in out).strip())
    return texts
