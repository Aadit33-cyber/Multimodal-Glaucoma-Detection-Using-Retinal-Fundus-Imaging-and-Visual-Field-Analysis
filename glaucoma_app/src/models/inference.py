"""
Inference layer for the glaucoma detection app.

Loads the trained artifacts from train_pipeline.py and exposes:
    predict_vf(vf_features)      -> P_vf   (calibrated probability)
    predict_oct(oct_features)    -> P_oct
    predict_risk(clinical_features) -> P_risk
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from glaucoma_app.src.config import MODEL_VF, MODEL_OCT, MODEL_RISK

_artifacts: dict = {}


def _load(name: str, path: Path):
    if name in _artifacts:
        return _artifacts[name]
    bundle = joblib.load(path)
    _artifacts[name] = bundle
    return bundle


def _align(X: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Reindex / fill so X matches the model's expected feature order."""
    X = X.copy()
    for f in feature_names:
        if f not in X.columns:
            X[f] = np.nan
    X = X[feature_names]
    return X


def predict_vf(vf_features: Dict[str, float]) -> float:
    """P_vf from the 61-point VF map (+ summary features)."""
    bundle = _load("vf", MODEL_VF)
    pipe = bundle["pipeline"]
    X = pd.DataFrame([vf_features])
    X = _align(X, bundle["feature_names"])
    return float(pipe.predict_proba(X)[:, 1][0])


def predict_oct(oct_features: Dict[str, float]) -> float:
    """P_oct from OCT RNFL quadrants (Mean, S, N, I, T)."""
    bundle = _load("oct", MODEL_OCT)
    pipe = bundle["pipeline"]
    X = pd.DataFrame([oct_features])
    X = _align(X, bundle["feature_names"])
    return float(pipe.predict_proba(X)[:, 1][0])


def predict_risk(clinical_features: Dict[str, float]) -> float:
    """P_risk from clinical risk factors (Age, Gender, IOP, Pachymetry, ...)."""
    bundle = _load("risk", MODEL_RISK)
    pipe = bundle["pipeline"]
    X = pd.DataFrame([clinical_features])
    X = _align(X, bundle["feature_names"])
    return float(pipe.predict_proba(X)[:, 1][0])


def model_feature_names() -> dict:
    return {
        "vf": joblib.load(MODEL_VF)["feature_names"],
        "oct": joblib.load(MODEL_OCT)["feature_names"],
        "risk": joblib.load(MODEL_RISK)["feature_names"],
    }
