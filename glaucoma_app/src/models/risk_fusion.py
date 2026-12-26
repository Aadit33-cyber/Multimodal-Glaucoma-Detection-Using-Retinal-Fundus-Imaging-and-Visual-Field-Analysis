"""
Late-fusion engine: blends (P_vf, P_oct, P_risk) into a single 0-100
glaucoma risk score with a per-modality breakdown.
"""

from __future__ import annotations

from typing import Dict, Optional

from glaucoma_app.src.config import FUSION_WEIGHTS


def fusion_score(
    p_vf: Optional[float] = None,
    p_oct: Optional[float] = None,
    p_risk: Optional[float] = None,
    weights: Optional[dict] = None,
) -> dict:
    """
    Blend calibrated probabilities into a 0-100 glaucoma risk score.

    Missing modalities (None) are dropped and weights are re-normalised over
    the available ones, so the app can run even before OCT/fundus are uploaded.

    Returns
    -------
    dict with:
        risk_score        : float 0-100 (or None)
        risk_band         : "Low" / "Moderate" / "High" / "Unknown"
        breakdown         : {modality: {probability, weight, contribution_percent}}
        modalities_used   : list of modalities present
        message           : advisory text
    """
    weights = weights or FUSION_WEIGHTS
    mods: Dict[str, float] = {}
    if p_vf is not None:
        mods["vf"] = float(p_vf)
    if p_oct is not None:
        mods["oct"] = float(p_oct)
    if p_risk is not None:
        mods["risk"] = float(p_risk)

    if not mods:
        return {
            "risk_score": None,
            "risk_band": "Unknown",
            "breakdown": {},
            "modalities_used": [],
            "message": "No modality scores available yet.",
        }

    w = {k: weights.get(k, 1.0) for k in mods}
    wsum = sum(w.values())
    weighted = sum(mods[k] * w[k] for k in mods) / wsum
    risk_score = round(100.0 * weighted, 2)

    if risk_score < 30:
        band = "Low"
    elif risk_score < 60:
        band = "Moderate"
    else:
        band = "High"

    breakdown = {
        k: {
            "probability": round(mods[k], 4),
            "weight": round(w[k], 4),
            "contribution_percent": round(100.0 * mods[k] * w[k] / wsum, 2),
        }
        for k in mods
    }

    messages = {
        "Low": "Low estimated glaucoma risk. Continue routine monitoring.",
        "Moderate": "Moderate estimated glaucoma risk. Recommend ophthalmology review.",
        "High": "High estimated glaucoma risk. Prompt ophthalmology referral advised.",
    }

    return {
        "risk_score": risk_score,
        "risk_band": band,
        "breakdown": breakdown,
        "modalities_used": list(mods.keys()),
        "message": messages[band],
    }


def band_color(band: str) -> str:
    return {"Low": "#2ecc71", "Moderate": "#f1c40f", "High": "#e74c3c", "Unknown": "#95a5a6"}.get(band, "#95a5a6")
