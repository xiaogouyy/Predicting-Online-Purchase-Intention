"""Prediction API for the purchase-intent model (component D)."""

import sys
from pathlib import Path

# The shared feature schema lives in notebooks/schema.py (team rule: data code in notebooks/).
# The Docker image puts notebooks/ on PYTHONPATH; this line does the same for a local run.
_NOTEBOOKS = str(Path(__file__).resolve().parents[1] / "notebooks")
if _NOTEBOOKS not in sys.path:
    sys.path.append(_NOTEBOOKS)
