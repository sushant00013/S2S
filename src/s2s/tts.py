import numpy as np
import soundfile as sf

TTS_SR = 24000   # Kokoro 24 kHz audio banata hai

_pipe = None


def _get_pipe(lang_code="a"):
    global _pipe
    if _pipe is None:
        from kokoro import KPipeline
        _pipe = KPipeline(lang_code=lang_code)
    return _pipe


def synthesize(text: str, voice="af_heart", lang_code="a") -> np.ndarray:
    """English text se audio (float32, 24 kHz) banata hai. Khali text par khali array."""
    if not text.strip():
        return np.zeros(0, dtype="float32")
    pipe = _get_pipe(lang_code)
    chunks = []
    for _, _, audio in pipe(text, voice=voice):
        if audio is not None:
            chunks.append(np.asarray(audio, dtype="float32"))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype="float32")


def save_wav(path: str, audio: np.ndarray, sr: int = TTS_SR):
    sf.write(path, audio, sr)
