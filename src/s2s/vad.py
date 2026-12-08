import numpy as np
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = load_silero_vad()
    return _model


def detect_segments(
    wav: np.ndarray,
    sr: int = 16000,
    max_len: float = 20.0,
    min_len: float = 0.3,
    min_silence_ms: int = 500,
):
    """Bolne wale hisse dhoondta hai.

    Returns: [(start_sec, end_sec), ...]
    - max_len se lambe segments silence pe toot jate hain
    - min_len se chhote segments hata diye jate hain
    """
    stamps = get_speech_timestamps(
        torch.from_numpy(wav),
        _get_model(),
        sampling_rate=sr,
        return_seconds=True,
        min_silence_duration_ms=min_silence_ms,
        max_speech_duration_s=max_len,
        speech_pad_ms=100,
    )
    return [
        (s["start"], s["end"])
        for s in stamps
        if (s["end"] - s["start"]) >= min_len
    ]
