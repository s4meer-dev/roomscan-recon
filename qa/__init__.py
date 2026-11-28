"""QA gate and Job Report (verdict + anchored rescan instructions). Reads `formats/` only."""

from qa.gates import build_report, spatial_gates, verdict
from qa.thresholds import Thresholds

__all__ = ["Thresholds", "build_report", "spatial_gates", "verdict"]
