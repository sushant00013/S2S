import json
from pathlib import Path

import numpy as np
import yaml

from .audio import load_audio
from .vad import detect_segments
from .asr import transcribe_segments
from .mt import translate
from .tts import synthesize, save_wav, TTS_SR
from .schema import Segment


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run(input_path: str, lang: str, out_dir: str = "outputs", config_path="configs/config.yaml"):
    cfg = load_config(config_path)
    lang_cfg = cfg["languages"][lang]
    name = Path(input_path).stem

    # 1. audio + VAD
    wav = load_audio(input_path, cfg["sample_rate"])
    spans = detect_segments(wav, cfg["sample_rate"])
    print(f"[VAD] {len(spans)} segments")

    # 2. ASR
    asr = cfg["asr"]
    texts = transcribe_segments(
        wav, spans, cfg["sample_rate"],
        language=lang_cfg["whisper_lang"],
        model_size=asr["model_size"], device=asr["device"], compute_type=asr["compute_type"],
    )
    print("[ASR] done")

    # 3. MT
    english = translate(
        texts, src_lang=lang_cfg["m2m_src"], tgt_lang=cfg["mt"]["target_lang"],
        model_name=cfg["mt"]["model_name"],
    )
    print("[MT] done")

    # 4. TTS (segment by segment, beech mein chhota gap)
    tts = cfg["tts"]
    gap = np.zeros(int(tts["gap_seconds"] * TTS_SR), dtype="float32")
    pieces, segments = [], []
    for (start, end), src, en in zip(spans, texts, english):
        segments.append(Segment(start, end, src, en))
        audio = synthesize(en, voice=tts["voice"], lang_code=tts["lang_code"])
        if len(audio):
            pieces.append(audio)
            pieces.append(gap)
    print("[TTS] done")

    # 5. output
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wav_path = out / f"{name}_en.wav"
    json_path = out / f"{name}.json"
    final = np.concatenate(pieces) if pieces else np.zeros(0, dtype="float32")
    save_wav(str(wav_path), final)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"input": input_path, "language": lang, "output_audio": str(wav_path),
             "segments": [s.to_dict() for s in segments]},
            f, ensure_ascii=False, indent=2,
        )
    print(f"Saved: {wav_path}\nSaved: {json_path}")
    return segments
