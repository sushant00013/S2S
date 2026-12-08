# Khasi/Garo Speech-to-Speech Translation (to English)

Pipeline: audio -> VAD -> ASR -> MT -> TTS -> English audio + JSON

## Setup
    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    brew install ffmpeg espeak-ng

## Run
    python scripts/run_pipeline.py samples/test.wav --lang garo

Output goes to outputs/: <name>_en.wav and <name>.json

## Status
Step 1a: skeleton working with placeholder models.
Whisper and M2M-100 do not know Khasi/Garo yet, so translations are
not meaningful until the models are fine-tuned (Step 2).

## Structure
- src/s2s/: audio, vad, asr, mt, tts, pipeline
- configs/config.yaml: model and language settings
- scripts/run_pipeline.py: command line entry
