"""Put src/ on the import path, as `python src/<script>.py` does, so plain `pytest` works."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
