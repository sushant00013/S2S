import numpy as np
import soundfile as sf
import torch
import torchaudio

TARGET_SR = 16000


def load_audio(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Audio file ko 16 kHz mono float32 array mein badalta hai."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)                       # stereo -> mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), sr, target_sr
        ).numpy()
    return wav
