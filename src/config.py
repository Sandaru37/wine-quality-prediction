"""Central settings for the wine quality pipeline."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "winequality-red.csv"
MODEL_PATH = ROOT_DIR / "models" / "wine_model.pkl"
METRICS_PATH = ROOT_DIR / "outputs" / "metrics.csv"

TARGET = "quality"
TEST_SIZE = 0.2
RANDOM_STATE = 42