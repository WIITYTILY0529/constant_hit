"""Project paths shared by executable scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
W2D_FIGURES_DIR = PROJECT_ROOT / "outputs" / "w2d" / "figures" / "wasserstein"

def ensure_directories():
    """Create project directories when an analysis is explicitly run."""
    for directory in (RAW_DATA_DIR, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR, W2D_FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
