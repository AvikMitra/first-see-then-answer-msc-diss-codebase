# project paths - single source of truth

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COIN_DIR = ROOT / "data" / "eval" / "raw" / "coin"
OUT_DIR  = ROOT / "outputs" / "eval"
LOG_DIR  = ROOT / "logs"


def ensure_dirs() -> None:
    for d in (COIN_DIR / "videos", COIN_DIR / "annotations", OUT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
