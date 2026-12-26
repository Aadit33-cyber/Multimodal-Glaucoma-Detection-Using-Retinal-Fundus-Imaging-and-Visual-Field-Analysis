"""
Glaucoma Detection — Training & Late-Fusion Pipeline (Step 1)

Data sources
------------
1) `VF and clinical information.xlsx`  (sheets: Baseline, Follow-up)
   - 2-row header. Baseline = one row per eye (Subject Number x Laterality).
   - Features: 61-point visual-field sensitivity map (0-60 dB; -1 = blind spot),
               OCT RNFL thickness quadrants (Mean, S, N, I, T),
               Age, Gender, IOP, CCT (pachymetry).
   - Labels: Progression Status (PLR2/PLR3/MD) and Category of Glaucoma.
   - NOTE: this cohort is ALL glaucoma (OAG/ACG) — there are no healthy eyes,
     so a healthy-vs-glaucoma detection label does not exist here. Models A (VF)
     and B (OCT) are therefore trained on **progression (PLR2)** within glaucoma,
     which is a legitimate, label-validated binary task. Probabilities from A/B
     reflect progression/severity risk within glaucoma.

2) PAPILA (`patient_data_od.xlsx`, `patient_data_os.xlsx`)
   - 2-row header. One row per eye; same patient ID appears in OD and OS.
   - Features: Age, Gender, IOP (Pneumatic/Perkins), Pachymetry, Axial_Length,
               Refractive_Defect (dioptre_1, dioptre_2, astigmatism), VF_MD.
   - Label: Diagnosis (0 = healthy, 1 = glaucoma, 2 = suspect).
   - Fundus images in FundusImages/ named RET{ID}{OD|OS}.jpg.
   - Model C (clinical risk factors) trains here as a real **glaucoma detector**
     (Diagnosis = glaucoma vs healthy; suspect excluded from training).

Design
------
- Patient-level 5-fold GroupKFold: all eyes of a patient stay in the same fold
  (OD and OS never leak across train/test).
- Median imputation for missing values.
- Every model outputs a CALIBRATED probability (CalibratedClassifierCV).
- Late fusion blends (P_vf, P_oct, P_risk) into a single 0-100 glaucoma risk
  score, with a per-modality breakdown. Weights are re-normalised when a
  modality is missing (e.g. no OCT uploaded yet).
- Trained artifacts are saved to models/.

Run:
    python train_pipeline.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - xgboost optional
    HAS_XGB = False

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
VF_FILE = ROOT / "VF and clinical information.xlsx"
PAPILA_DIR = ROOT / "PapilaDB-PAPILA-17f8fa7746adb20275b5b6a0d99dc9dfe3007e9f"
PAPILA_OD = PAPILA_DIR / "ClinicalData" / "patient_data_od.xlsx"
PAPILA_OS = PAPILA_DIR / "ClinicalData" / "patient_data_os.xlsx"
FUNDUS_DIR = PAPILA_DIR / "FundusImages"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
VF_THRESHOLD_DEPRESSED = 10.0  # dB; sensitivity below this is a "depressed" point
CCT_REFERENCE = 545.0  # microns, reference corneal thickness for IOP adjustment

# Fusion weights (equal by default). Re-normalised over available modalities.
FUSION_WEIGHTS = {"vf": 1.0, "oct": 1.0, "risk": 1.0}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a 2-row MultiIndex header into 'level0__level1' strings.

    Excel merged cells leave the top level NaN for sub-columns (e.g. the
    'Progression Status' block spans PLR2/PLR3/MD). Forward-fill level 0 so
    every sub-column inherits its block name.
    """
    cols = list(df.columns)
    # Forward-fill the top header level across merged blocks.
    prev = ""
    filled = []
    for c in cols:
        l0, l1 = c
        l0 = str(l0).strip() if pd.notna(l0) else ""
        l1 = str(l1).strip() if pd.notna(l1) else ""
        if l0:
            prev = l0
        else:
            l0 = prev
        filled.append((l0, l1))
    new_cols = []
    for l0, l1 in filled:
        new_cols.append(f"{l0}__{l1}" if l1 else l0)
    df.columns = new_cols
    return df


def _drop_empty(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)


def _metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return {
        "auc": float(auc),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def _mean_std(vals) -> tuple[float, float]:
    vals = [v for v in vals if v == v]  # drop nan
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


# ---------------------------------------------------------------------------
# Image-quality hook (fundus) — blur / haziness check
# ---------------------------------------------------------------------------
def image_quality_check(image_path: str | Path) -> dict:
    """
    Basic fundus image quality check.
    Returns a dict with 'ok', 'score' (Laplacian variance), and 'warning'.
    Low variance => blurry / hazy / low-quality (e.g. RET013OD.jpg).
    """
    from PIL import Image
    from scipy import ndimage

    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    lap = ndimage.laplace(arr)
    score = float(lap.var())
    # Heuristic threshold; tune per camera. Below this => likely hazy/low quality.
    ok = score > 80.0
    return {
        "image": str(image_path),
        "laplacian_variance": round(score, 2),
        "ok": bool(ok),
        "warning": None if ok else (
            "Low image quality / possibly hazy (low edge contrast). "
            "Clinician review recommended before relying on OCT/fundus-derived signals."
        ),
    }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_vf_baseline() -> pd.DataFrame:
    """Load VF Baseline sheet; flatten 2-row header; one row per eye."""
    df = pd.read_excel(VF_FILE, sheet_name="Baseline", header=[0, 1])
    df = _drop_empty(df)
    df = _flatten_columns(df)
    # Identify columns by their level-0 name.
    col = {}
    for c in df.columns:
        l0 = c.split("__")[0]
        col.setdefault(l0, c)
    return df, col


def load_papila(od_path: Path, os_path: Path) -> pd.DataFrame:
    """Load PAPILA OD + OS, flatten headers, tag laterality, combine."""
    frames = []
    for path, lat in ((od_path, "OD"), (os_path, "OS")):
        df = pd.read_excel(path, header=[0, 1])
        df = _drop_empty(df)
        df = _flatten_columns(df)
        df["Laterality"] = lat
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # Normalise id column (column 0 holds the patient ID in PAPILA).
    df = df.rename(columns={df.columns[0]: "ID"})
    return df


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------
def build_vf_features(df: pd.DataFrame, col: dict):
    """
    Model A features from the 61-point VF map (+ summary features).
    Returns X (DataFrame), y (PLR2 progression), groups (Subject Number).
    """
    subj_col = col["Subject Number"]
    vf_cols = [c for c in df.columns if c.startswith("VF__")]
    vf_cols = sorted(vf_cols, key=lambda c: int(c.split("__")[1]))

    vf_raw = df[vf_cols].copy()
    # -1 marks the blind spot -> treat as missing, then impute.
    n_blindspot = (vf_raw == -1).sum(axis=1)
    vf_clean = vf_raw.replace(-1, np.nan)

    vf_mean = vf_clean.mean(axis=1)
    vf_std = vf_clean.std(axis=1)
    vf_min = vf_clean.min(axis=1)
    vf_max = vf_clean.max(axis=1)
    n_depressed = (vf_clean < VF_THRESHOLD_DEPRESSED).sum(axis=1)

    X = pd.DataFrame({f"vf_{i}": vf_clean[c] for i, c in enumerate(vf_cols)})
    X["vf_mean"] = vf_mean
    X["vf_std"] = vf_std
    X["vf_min"] = vf_min
    X["vf_max"] = vf_max
    X["vf_n_depressed"] = n_depressed
    X["vf_n_blindspot"] = n_blindspot

    y = df[col["Progression Status"]].astype(int)
    groups = df[subj_col]
    feature_names = list(X.columns)
    return X, y, groups, feature_names


def build_oct_features(df: pd.DataFrame, col: dict):
    """
    Model B features: OCT RNFL quadrants (Mean, S, N, I, T).
    Returns X, y (PLR2 progression), groups (Subject Number).
    """
    oct_cols = [f"OCT RNFL thickness__{q}" for q in ["Mean", "S", "N", "I", "T"]
                if f"OCT RNFL thickness__{q}" in col.values()]
    # Fallback: match by suffix if exact name differs.
    if not oct_cols:
        oct_cols = [c for c in df.columns if c.startswith("OCT RNFL thickness__")]
    X = df[oct_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce")  # some cells use '/' as placeholder
    X.columns = [f"oct_{c.split('__')[1]}" for c in X.columns]
    y = df[col["Progression Status"]].astype(int)
    groups = df[col["Subject Number"]]
    feature_names = list(X.columns)
    return X, y, groups, feature_names


def build_clinical_features_vf(df: pd.DataFrame, col: dict):
    """
    Clinical features available in the VF file: Age, Gender, IOP, CCT
    (+ a simple CCT-adjusted IOP). Target = PLR2 progression.
    """
    df = df.copy()
    gender_map = {"F": 1, "M": 0, "f": 1, "m": 0}
    df["clin_gender"] = df[col["Gender"]].map(gender_map).astype(float)
    X = pd.DataFrame({
        "clin_age": pd.to_numeric(df[col["Age"]], errors="coerce"),
        "clin_gender": df["clin_gender"],
        "clin_iop": pd.to_numeric(df[col["IOP"]], errors="coerce"),
        "clin_cct": pd.to_numeric(df[col["CCT"]], errors="coerce"),
    })
    # Pachymetry-adjusted IOP (approx. Ehlers-type correction direction).
    X["clin_iop_cct_adj"] = X["clin_iop"] + 0.02 * (X["clin_cct"] - CCT_REFERENCE)
    y = df[col["Progression Status"]].astype(int)
    groups = df[col["Subject Number"]]
    feature_names = list(X.columns)
    return X, y, groups, feature_names


def build_clinical_features_papila(df: pd.DataFrame):
    """
    Model C features from PAPILA: Age, Gender, IOP, Pachymetry, Axial_Length,
    Refractive error (+ CCT-adjusted IOP). Target = Diagnosis (glaucoma vs
    healthy; suspect excluded).
    """
    df = df.copy()
    # IOP: prefer Pneumatic, fall back to Perkins.
    iop_cols = [c for c in df.columns if c.startswith("IOP__")]
    pneumatic = [c for c in iop_cols if c.endswith("__Pneumatic")]
    perkins = [c for c in iop_cols if c.endswith("__Perkins")]
    iop = pd.to_numeric(df[pneumatic[0]], errors="coerce") if pneumatic else pd.Series(np.nan, index=df.index)
    if perkins:
        iop = iop.fillna(pd.to_numeric(df[perkins[0]], errors="coerce"))

    ref_cols = [c for c in df.columns if c.startswith("Refractive_Defect__")]
    d1 = [c for c in ref_cols if c.endswith("__dioptre_1")]
    d2 = [c for c in ref_cols if c.endswith("__dioptre_2")]
    ast = [c for c in ref_cols if c.endswith("__astigmatism")]
    sph_eq = (
        pd.to_numeric(df[d1[0]], errors="coerce")
        + 0.5 * pd.to_numeric(df[d2[0]], errors="coerce")
    ) if d1 and d2 else pd.Series(np.nan, index=df.index)

    X = pd.DataFrame({
        "clin_age": pd.to_numeric(df["Age__Age"], errors="coerce"),
        "clin_gender": pd.to_numeric(df["Gender__Gender"], errors="coerce"),
        "clin_iop": iop,
        "clin_pachymetry": pd.to_numeric(df["Pachymetry__Pachymetry"], errors="coerce"),
        "clin_axial_length": pd.to_numeric(df["Axial_Length__Axial_Length"], errors="coerce"),
        "clin_spherical_equiv": sph_eq,
        "clin_astigmatism": pd.to_numeric(df[ast[0]], errors="coerce") if ast else np.nan,
    })
    X["clin_iop_cct_adj"] = X["clin_iop"] + 0.02 * (X["clin_pachymetry"] - CCT_REFERENCE)

    # Target: glaucoma (1) vs healthy (0); exclude suspect (2).
    diag_col = [c for c in df.columns if c.startswith("Diagnosis__")][0]
    y = pd.to_numeric(df[diag_col], errors="coerce")
    valid = y.isin([0.0, 1.0])
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)
    groups = df.loc[valid, "ID"].reset_index(drop=True)
    feature_names = list(X.columns)
    return X, y, groups, feature_names


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def make_base_model(use_xgb: bool = True):
    if use_xgb and HAS_XGB:
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="auc",
            n_jobs=1,
            random_state=RANDOM_STATE,
        )
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )


def make_pipeline(use_xgb: bool = True) -> Pipeline:
    """Impute (median) -> scale -> model, with sigmoid calibration."""
    base = make_base_model(use_xgb)
    calibrated = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", calibrated),
    ])
    return pipe


# ---------------------------------------------------------------------------
# Patient-level grouped CV (no OD/OS leakage)
# ---------------------------------------------------------------------------
def grouped_cv_evaluate(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                        name: str, use_xgb: bool = True) -> dict:
    """
    5-fold GroupKFold CV. Guarantees no patient (group) appears in both train
    and test. Returns per-fold metrics + aggregated mean/std and OOF probs.
    """
    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = []
    oof_prob = np.full(len(y), np.nan)
    oof_y = np.full(len(y), np.nan)

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        # Leakage guard: no shared group between train and test.
        assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[te])), "Group leakage!"
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y.iloc[tr], y.iloc[te]

        pipe = make_pipeline(use_xgb=use_xgb)
        pipe.fit(X_tr, y_tr)
        p_te = pipe.predict_proba(X_te)[:, 1]

        oof_prob[te] = p_te
        oof_y[te] = y_te.values
        m = _metrics(y_te.values, p_te)
        m["fold"] = fold
        m["n_train"] = int(len(y_tr))
        m["n_test"] = int(len(y_te))
        folds.append(m)

    agg = {}
    for k in ["auc", "f1", "sensitivity", "specificity"]:
        vals = [f[k] for f in folds if f[k] == f[k]]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
        agg[k + "_std"] = float(np.std(vals)) if vals else float("nan")

    # Overall OOF metrics (concatenated test predictions across folds).
    valid = ~np.isnan(oof_prob)
    oof = _metrics(oof_y[valid], oof_prob[valid]) if valid.any() else {}

    return {
        "model": name,
        "n_samples": int(len(y)),
        "n_patients": int(pd.Series(groups).nunique()),
        "n_progressors": int(y.sum()),
        "folds": folds,
        "aggregate": agg,
        "oof": oof,
    }


# ---------------------------------------------------------------------------
# Train final model on ALL data + save artifact
# ---------------------------------------------------------------------------
def train_and_save(X: pd.DataFrame, y: pd.Series, feature_names: list,
                   path: Path, use_xgb: bool = True) -> dict:
    pipe = make_pipeline(use_xgb=use_xgb)
    pipe.fit(X, y)
    joblib.dump({
        "pipeline": pipe,
        "feature_names": feature_names,
    }, path)
    return {"path": str(path), "n_features": len(feature_names),
            "n_samples": int(len(y))}


# ---------------------------------------------------------------------------
# Late fusion
# ---------------------------------------------------------------------------
def fusion_score(p_vf: float | None, p_oct: float | None, p_risk: float | None,
                 weights: dict | None = None) -> dict:
    """
    Blend calibrated probabilities into a 0-100 glaucoma risk score with
    per-modality breakdown. Missing modalities (None) are dropped and weights
    re-normalised over the available ones.
    """
    weights = weights or FUSION_WEIGHTS
    mods = {}
    if p_vf is not None:
        mods["vf"] = float(p_vf)
    if p_oct is not None:
        mods["oct"] = float(p_oct)
    if p_risk is not None:
        mods["risk"] = float(p_risk)

    if not mods:
        return {"risk_score": None, "breakdown": {},
                "message": "No modality scores available."}

    w = {k: weights.get(k, 1.0) for k in mods}
    wsum = sum(w.values())
    weighted = sum(mods[k] * w[k] for k in mods) / wsum
    risk_score = round(100.0 * weighted, 2)

    breakdown = {
        k: {
            "probability": round(mods[k], 4),
            "weight": round(w[k], 4),
            "contribution_percent": round(100.0 * mods[k] * w[k] / wsum, 2),
        }
        for k in mods
    }

    if risk_score < 30:
        band = "Low"
    elif risk_score < 60:
        band = "Moderate"
    else:
        band = "High"

    return {
        "risk_score": risk_score,
        "risk_band": band,
        "breakdown": breakdown,
        "modalities_used": list(mods.keys()),
        "message": None,
    }


def risk_band_label(score: float | None) -> str:
    if score is None:
        return "Unknown"
    if score < 30:
        return "Low"
    if score < 60:
        return "Moderate"
    return "High"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("GLAUCOMA DETECTION — TRAINING / LATE-FUSION PIPELINE (STEP 1)")
    print("=" * 72)

    use_xgb = HAS_XGB
    print(f"[info] XGBoost available: {use_xgb} (falling back to RandomForest if False)")
    print(f"[info] GroupKFold n_splits={N_SPLITS}, patient-level (no OD/OS leakage)")
    print(f"[info] Median imputation + sigmoid calibration for all models")
    print()

    # ------------------------------------------------------------------
    # Load VF Baseline
    # ------------------------------------------------------------------
    print("[1/4] Loading VF Baseline ...")
    vf_df, vf_col = load_vf_baseline()
    print(f"     Loaded {len(vf_df)} eyes / {vf_df[vf_col['Subject Number']].nunique()} patients")
    print(f"     Category of Glaucoma: {vf_df[vf_col['Category of Glaucoma']].value_counts(dropna=False).to_dict()}")
    print(f"     PLR2 progression: {vf_df[vf_col['Progression Status']].value_counts(dropna=False).to_dict()}")
    print()

    # ------------------------------------------------------------------
    # Model A — Visual Field (progression within glaucoma)
    # ------------------------------------------------------------------
    print("[2/4] Model A — Visual Field (61-pt map + summaries; target = PLR2 progression)")
    X_a, y_a, g_a, feat_a = build_vf_features(vf_df, vf_col)
    res_a = grouped_cv_evaluate(X_a, y_a, g_a, "Model A — Visual Field", use_xgb=use_xgb)
    art_a = train_and_save(X_a, y_a, feat_a, MODEL_DIR / "model_vf.joblib", use_xgb=use_xgb)
    print(f"     CV AUC={res_a['aggregate']['auc']:.3f} ± {res_a['aggregate']['auc_std']:.3f} | "
          f"F1={res_a['aggregate']['f1']:.3f} | Sens={res_a['aggregate']['sensitivity']:.3f} | "
          f"Spec={res_a['aggregate']['specificity']:.3f}")
    print(f"     Saved -> {art_a['path']}")
    print()

    # ------------------------------------------------------------------
    # Model B — OCT RNFL (progression within glaucoma)
    # ------------------------------------------------------------------
    print("[3/4] Model B — OCT RNFL quadrants (Mean,S,N,I,T; target = PLR2 progression)")
    X_b, y_b, g_b, feat_b = build_oct_features(vf_df, vf_col)
    res_b = grouped_cv_evaluate(X_b, y_b, g_b, "Model B — OCT RNFL", use_xgb=use_xgb)
    art_b = train_and_save(X_b, y_b, feat_b, MODEL_DIR / "model_oct.joblib", use_xgb=use_xgb)
    print(f"     CV AUC={res_b['aggregate']['auc']:.3f} ± {res_b['aggregate']['auc_std']:.3f} | "
          f"F1={res_b['aggregate']['f1']:.3f} | Sens={res_b['aggregate']['sensitivity']:.3f} | "
          f"Spec={res_b['aggregate']['specificity']:.3f}")
    print(f"     Saved -> {art_b['path']}")
    print()

    # ------------------------------------------------------------------
    # Model C — Clinical risk factors (PAPILA; glaucoma vs healthy)
    # ------------------------------------------------------------------
    print("[4/4] Model C — Clinical risk factors (PAPILA; target = Diagnosis glaucoma vs healthy)")
    pap = load_papila(PAPILA_OD, PAPILA_OS)
    print(f"     Loaded PAPILA OD+OS: {len(pap)} eyes / {pap['ID'].nunique()} patients")
    print(f"     Diagnosis: {pap[[c for c in pap.columns if c.startswith('Diagnosis__')][0]].value_counts(dropna=False).to_dict()}")
    X_c, y_c, g_c, feat_c = build_clinical_features_papila(pap)
    print(f"     Training samples (healthy/glaucoma only): {len(X_c)} "
          f"/ glaucoma={int(y_c.sum())} / healthy={int(len(y_c)-y_c.sum())}")
    res_c = grouped_cv_evaluate(X_c, y_c, g_c, "Model C — Clinical Risk", use_xgb=use_xgb)
    art_c = train_and_save(X_c, y_c, feat_c, MODEL_DIR / "model_risk.joblib", use_xgb=use_xgb)
    print(f"     CV AUC={res_c['aggregate']['auc']:.3f} ± {res_c['aggregate']['auc_std']:.3f} | "
          f"F1={res_c['aggregate']['f1']:.3f} | Sens={res_c['aggregate']['sensitivity']:.3f} | "
          f"Spec={res_c['aggregate']['specificity']:.3f}")
    print(f"     Saved -> {art_c['path']}")
    print()

    # ------------------------------------------------------------------
    # Save metrics + config
    # ------------------------------------------------------------------
    report = {
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "schema_note": (
            "VF file is an all-glaucoma cohort: Models A (VF) & B (OCT) trained on "
            "PLR2 progression (within glaucoma). PAPILA provides healthy/glaucoma "
            "labels: Model C (clinical) trained on Diagnosis = glaucoma vs healthy."
        ),
        "fusion_weights": FUSION_WEIGHTS,
        "models": {
            "visual_field": {"metrics": res_a, "artifact": art_a},
            "oct_rnfl": {"metrics": res_b, "artifact": art_b},
            "clinical_risk": {"metrics": res_c, "artifact": art_c},
        },
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("=" * 72)
    print("SUMMARY — 5-FOLD GROUPED CV (patient-level, no OD/OS leakage)")
    print("=" * 72)
    for key, label in (("visual_field", "Model A — Visual Field"),
                       ("oct_rnfl", "Model B — OCT RNFL"),
                       ("clinical_risk", "Model C — Clinical Risk")):
        m = report["models"][key]["metrics"]["aggregate"]
        print(f"{label:30s} AUC={m['auc']:.3f}±{m['auc_std']:.3f}  "
              f"F1={m['f1']:.3f}  Sens={m['sensitivity']:.3f}  Spec={m['specificity']:.3f}")
    print("=" * 72)
    print(f"Artifacts + metrics saved to: {MODEL_DIR}")
    print()
    print("FUSION EXAMPLE (equal weights, all modalities available):")
    ex = fusion_score(0.70, 0.55, 0.40)
    print(f"  P_vf=0.70, P_oct=0.55, P_risk=0.40 -> risk_score={ex['risk_score']} "
          f"({ex['risk_band']})")
    print("  Breakdown:", {k: v["contribution_percent"] for k, v in ex["breakdown"].items()})
    print()
    print("NEXT: build the UI — in-app visual field test -> OCT/fundus upload -> "
          "clinical risk-factor form -> final risk-score dashboard.")


if __name__ == "__main__":
    main()
