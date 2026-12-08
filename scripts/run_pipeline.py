import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.s2s.pipeline import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Khasi/Garo speech to English speech")
    p.add_argument("input", help="input audio file (wav/mp3)")
    p.add_argument("--lang", choices=["garo", "khasi"], default="garo")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    run(args.input, args.lang, args.out)
