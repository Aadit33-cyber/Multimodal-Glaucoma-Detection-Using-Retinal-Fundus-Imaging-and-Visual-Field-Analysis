# Glaucoma Detection App

Beautiful, medical-grade Streamlit UI for multimodal glaucoma risk assessment.

## Four-step flow

1. **Visual field test (in-app)** — enter the 61-point sensitivity map (dB; `-1` = blind spot) → `P_vf`
2. **OCT & fundus upload** — RNFL quadrants (Mean, S, N, I, T) → `P_oct`; fundus image gets a basic quality/haze check
3. **Clinical risk-factor form** — Age, Gender, IOP, Pachymetry, Axial Length, Refractive error → `P_risk`
4. **Risk-score dashboard** — late fusion of `(P_vf, P_oct, P_risk)` → single **0–100 glaucoma risk score** with per-modality breakdown and risk band (Low / Moderate / High)

## Run locally

```bash
cd glaucoma_app
python -m pip install -r requirements.txt
streamlit run ui/streamlit_app.py
```

The app loads the trained artifacts produced by `train_pipeline.py` (at the project root, `models/`):
- `model_vf.joblib` — visual field model
- `model_oct.joblib` — OCT RNFL model
- `model_risk.joblib` — clinical risk model
- `metrics.json` — 5-fold grouped CV results

## Folder structure

```
glaucoma_app/
├── app.py                      # optional thin entrypoint
├── src/
│   ├── config.py               # paths, constants, design tokens
│   └── models/
│       ├── inference.py        # load trained artifacts; predict P_vf / P_oct / P_risk
│       └── risk_fusion.py      # late fusion → 0–100 score + per-modality breakdown
├── ui/
│   ├── streamlit_app.py        # main 4-step wizard
│   ├── theme.py                # medical-grade CSS / design tokens
│   └── components/
│       ├── visual_field_test.py
│       ├── oct_upload.py
│       ├── risk_factors_form.py
│       └── risk_score_dashboard.py
├── assets/                     # logo, styles
├── data/uploads/               # patient uploads (OCT PDFs, fundus images)
├── tests/
├── requirements.txt
└── README.md
```

## Model provenance

Trained with **patient-level 5-fold GroupKFold** (OD and OS of the same patient never leak across train/test) and **median imputation**; all outputs are **calibrated probabilities**.

> Data note: the VF cohort (`VF and clinical information.xlsx`) is all-glaucoma, so Models A (VF) and B (OCT) were trained on progression (PLR2) within glaucoma. PAPILA supplies the healthy/glaucoma label for Model C (clinical detector). This is a decision-support aid, not a diagnosis.
