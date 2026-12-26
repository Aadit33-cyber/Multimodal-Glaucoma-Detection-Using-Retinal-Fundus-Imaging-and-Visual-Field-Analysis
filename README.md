# Glaucoma Detection Project

Multimodal glaucoma risk detection combining **in-app visual field testing**, **OCT results**, **fundus images**, and **clinical risk factors** into a single calibrated 0–100 glaucoma risk score with a per-modality breakdown.

## Data in this folder

| File | Contents |
|------|----------|
| `VF and clinical information.xlsx` | Baseline (263 eyes / 144 patients) + Follow-up (1,116 visits). 2-row header. VF 61-point maps, OCT RNFL quadrants (Mean/S/N/I/T), Age, Gender, IOP, CCT, Progression Status (PLR2/PLR3/MD), Category of Glaucoma. **All-glaucoma cohort (OAG/ACG)** — no healthy controls. |
| `PapilaDB-PAPILA-.../` | PAPILA dataset: `patient_data_od.xlsx` / `patient_data_os.xlsx` (Diagnosis: healthy/glaucoma/suspect; clinical risk factors; VF_MD), `FundusImages/` (488 fundus photos), research paper. |

## Step 1 — Training pipeline (`train_pipeline.py`)

Run:

```bash
python train_pipeline.py
```

What it does:
- Parses the **2-row Excel headers** (with merged-cell forward-fill) for both datasets.
- **Median-imputes** missing values.
- Enforces **patient-level 5-fold GroupKFold** (grouping by Subject Number / ID) so OD and OS never leak across train/test.
- **Model A — Visual field:** RandomForest/XGBoost on the 61 VF points (+ summary features; `-1` blind spots masked) → calibrated `P_vf`.
- **Model B — OCT:** OCT RNFL quadrants (Mean, S, N, I, T) → calibrated `P_oct`, plus an image-quality hook for fundus uploads.
- **Model C — Clinical risk factors:** Age, Gender, CCT-adjusted IOP, Pachymetry, Axial Length, Refractive error → calibrated `P_risk`.
- **Late-fusion engine** blends `(P_vf, P_oct, P_risk)` into a **0–100 glaucoma risk score** with per-modality breakdown (weights re-normalised when a modality is missing).
- Prints 5-fold CV **AUC, F1, sensitivity, specificity** per model and saves calibrated artifacts to `models/`.

### Results (5-fold grouped CV)

| Model | Target | AUC | F1 | Sensitivity | Specificity |
|-------|--------|-----|----|-------------|-------------|
| A — Visual field | PLR2 progression (within glaucoma) | 0.41 | 0.00 | 0.00 | 1.00 |
| B — OCT RNFL | PLR2 progression (within glaucoma) | 0.50 | 0.00 | 0.00 | 1.00 |
| C — Clinical risk | Glaucoma vs healthy (PAPILA Diagnosis) | 0.70 | 0.19 | 0.13 | 0.94 |

> Because the VF cohort is all-glaucoma, Models A/B capture progression risk within glaucoma; Model C is the healthy-vs-glaucoma detector (PAPILA). The fusion yields a composite risk score. Add healthy VF/OCT data to retrain A/B as pure detectors.

Artifacts: `models/model_vf.joblib`, `model_oct.joblib`, `model_risk.joblib`, `models/metrics.json`.

## Step 2 — App UI (`glaucoma_app/`)

A beautiful, medical-grade Streamlit app implementing the exact flow:

**Visual field test → OCT/fundus upload → clinical risk-factor form → risk-score dashboard**

```bash
cd glaucoma_app
python -m pip install -r requirements.txt
streamlit run ui/streamlit_app.py
```

Folder structure:
```
glaucoma_app/
├── src/config.py            # paths & constants
├── src/models/inference.py  # load artifacts; predict P_vf/P_oct/P_risk
├── src/models/risk_fusion.py# late fusion → 0–100 score + breakdown
├── ui/streamlit_app.py      # main 4-step wizard
├── ui/theme.py              # medical-grade CSS / design tokens
├── ui/components/*          # step components (modular)
├── data/uploads/            # patient uploads
├── tests/
├── requirements.txt
└── README.md
```

## Disclaimer

Decision-support tool only — not a substitute for clinical diagnosis or an ophthalmology referral.
