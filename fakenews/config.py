"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Label encoding used everywhere: 1 = fake, 0 = real.
LABELS = {0: "REAL", 1: "FAKE"}
RANDOM_STATE = 42
MIN_TEXT_CHARS = 20
