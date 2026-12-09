"""Tokenization and transformer architecture."""

from pathlib import Path

PHASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PHASE_DIR / "artifacts"
CORPUS_PATH = PHASE_DIR.parents[1] / "tests" / "fixtures" / "tinyshakespeare.txt"
