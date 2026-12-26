"""Glaucoma Detection App — configuration & paths."""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]          # glaucoma_app/
PROJECT_ROOT = APP_ROOT.parent                          # Glaucoma-project/
MODEL_DIR = PROJECT_ROOT / "models"

# Trained artifact names (produced by train_pipeline.py)
MODEL_VF = MODEL_DIR / "model_vf.joblib"
MODEL_OCT = MODEL_DIR / "model_oct.joblib"
MODEL_RISK = MODEL_DIR / "model_risk.joblib"
METRICS = MODEL_DIR / "metrics.json"

# Visual field test constants (in-app perimetry)
VF_N_POINTS = 61
VF_POINTS = list(range(61))  # 0..60 sensitivity points (dB)
BLINDSPOT_POINTS = { -1 }    # -1 marks the physiological blind spot

# Risk score bands
BAND_LOW = 30
BAND_MODERATE = 60

# Default late-fusion weights (equal). Tunable per clinic.
FUSION_WEIGHTS = {"vf": 1.0, "oct": 1.0, "risk": 1.0}

# Clinical reference values (for flags / counseling)
IOP_NORMAL_MAX = 21.0          # mmHg
CCT_NORMAL = 545.0             # microns
MD_NORMAL_MIN = -1.0           # dB (approx normal VF mean deviation)

PAGE_TITLE = "Glaucoma Risk Detection"
PAGE_ICON = "👁️"
