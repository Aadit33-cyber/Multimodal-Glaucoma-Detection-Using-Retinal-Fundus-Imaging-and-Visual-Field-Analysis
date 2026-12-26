"""
Glaucoma Detection App — Streamlit UI (Step 2 of the design).

Four-step wizard:
  1. In-app visual field test  (61-point sensitivity map -> P_vf)
  2. OCT results + fundus upload (RNFL quadrants -> P_oct; image-quality hook)
  3. Clinical risk-factor form   (Age, Gender, IOP, Pachymetry, ... -> P_risk)
  4. Risk-score dashboard        (late fusion -> 0-100 score + per-modality breakdown)

Run:
    cd glaucoma_app
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# --- make `glaucoma_app.src` importable ------------------------------------
APP_ROOT = Path(__file__).resolve().parents[1]          # glaucoma_app/
PROJECT_ROOT = APP_ROOT.parent                          # Glaucoma-project/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glaucoma_app.src.config import (
    PAGE_TITLE, PAGE_ICON, VF_N_POINTS, VF_POINTS, BLINDSPOT_POINTS,
    IOP_NORMAL_MAX, CCT_NORMAL, MD_NORMAL_MIN, BAND_LOW, BAND_MODERATE,
    FUSION_WEIGHTS,
)
from glaucoma_app.ui.theme import CSS, band_color
from glaucoma_app.src.models.inference import predict_vf, predict_oct, predict_risk
from glaucoma_app.src.models.risk_fusion import fusion_score

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

STEPS = [
    ("1", "Visual field test"),
    ("2", "OCT & fundus upload"),
    ("3", "Clinical risk factors"),
    ("4", "Risk score dashboard"),
]

if "step" not in st.session_state:
    st.session_state.step = 0
if "vf_map" not in st.session_state:
    st.session_state.vf_map = {p: 24.0 for p in VF_POINTS}  # default normal-ish
if "oct_vals" not in st.session_state:
    st.session_state.oct_vals = {"Mean": 100.0, "S": 100.0, "N": 100.0, "I": 100.0, "T": 100.0}
if "fundus_file" not in st.session_state:
    st.session_state.fundus_file = None
if "fundus_quality" not in st.session_state:
    st.session_state.fundus_quality = None
if "clinical" not in st.session_state:
    st.session_state.clinical = {}
if "result" not in st.session_state:
    st.session_state.result = None


def header():
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.caption("Multimodal glaucoma risk assessment — visual field · OCT · clinical risk factors · late fusion")


def stepper():
    cols = st.columns(len(STEPS))
    for i, (num, label) in enumerate(STEPS):
        with cols[i]:
            done = i < st.session_state.step
            cur = i == st.session_state.step
            cls = "done" if done else ("current" if cur else "todo")
            st.markdown(
                f'<div class="step {cls}"></div>'
                f'<div class="step-label">{label}</div>',
                unsafe_allow_html=True,
            )
    # tiny inline stepper CSS (dots)
    st.markdown(
        '<style>.step.todo{background:var(--border)}</style>', unsafe_allow_html=True
    )


def nav(disabled_next: bool = False):
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.session_state.step > 0:
            if st.button("← Back", key="btn_back"):
                st.session_state.step -= 1
                st.rerun()
    with c2:
        if st.session_state.step < len(STEPS) - 1 and not disabled_next:
            if st.button("Continue →", key="btn_next"):
                st.session_state.step += 1
                st.rerun()
    with c3:
        if st.session_state.step == len(STEPS) - 1 and st.session_state.result is not None:
            if st.button("Start new assessment", key="btn_restart"):
                for k in list(st.session_state.keys()):
                    del st.session_state[k]
                st.rerun()


# ===========================================================================
# STEP 1 — In-app visual field test
# ===========================================================================
# ===========================================================================
# STEP 1 — Live 24-2 Visual Field test (per-eye simulation)
# ===========================================================================
def _compute_pvf_from_results(results: dict) -> float:
    """Map combined 24-2 dB maps into the trained VF model's feature space."""
    all_db = []
    for r in results.values():
        for pt in r["points"]:
            all_db.append(float(pt["db"]))
    arr = np.array(all_db, dtype=float)
    # Humphrey dB (0 brightest .. 36 dimmest) -> 0-60-like sensitivity scale
    sens = arr * (60.0 / 36.0)
    vf_features = {f"vf_{i}": np.nan for i in range(61)}
    vf_features.update({
        "vf_mean": float(np.mean(sens)),
        "vf_std": float(np.std(sens)),
        "vf_min": float(np.min(sens)),
        "vf_max": float(np.max(sens)),
        "vf_n_depressed": int(np.sum(sens < 10.0)),
        "vf_n_blindspot": 0,
    })
    return predict_vf(vf_features)


def step_visual_field():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🧪 Step 1 · Live 24-2 Visual Field Test</div>', unsafe_allow_html=True)
    st.caption("Humphrey 24-2-style perimetry simulation — dark room, staircase thresholding, reliability checks.")

    results = st.session_state.setdefault("vf_results", {})
    just = st.session_state.pop("vf_just_finished", None)
    eye = st.session_state.get("vf_eye")

    od = results.get("OD")
    os_ = results.get("OS")
    both = bool(od and os_)

    c1, c2 = st.columns(2)

    def badge(e, r):
        if not r:
            return f"**{e}**: not tested yet"
        rel = r["reliability"]
        ok = rel["fixationLosses"] <= 2 and rel["falsePositives"] <= 2 and rel["falseNegatives"] <= 2
        return f"**{e}**: MD {r['md']:.1f} dB · VFI {r['vfi']}% · reliability {'OK' if ok else 'POOR'}"

    c1.write(badge("OD", od))
    c2.write(badge("OS", os_))

    if just:
        st.success(f"Eye {just} test complete.")

    if not eye:
        st.write("Select which eye to test first (Right Eye OD is standard):")
        b1, b2 = st.columns(2)
        if b1.button("Right Eye (OD) — test first", key="vf_sel_od", use_container_width=True):
            st.session_state.vf_eye = "OD"
            st.rerun()
        if b2.button("Left Eye (OS)", key="vf_sel_os", use_container_width=True):
            st.session_state.vf_eye = "OS"
            st.rerun()
    elif eye not in results:
        st.info(
            f"Testing **{eye}**. Cover your {'LEFT' if eye == 'OD' else 'RIGHT'} eye gently "
            f"(do not press on the eyeball), keep your {'RIGHT' if eye == 'OD' else 'LEFT'} eye "
            f"fixed on the central orange dot, and press SPACE whenever you see a flash."
        )
        from glaucoma_app.ui.components.visual_field_sim import vf_component_html
        comp = components.html(vf_component_html(eye), height=810, width=650)
        if comp:
            try:
                data = json.loads(comp)
            except Exception:
                data = None
            if data:
                results[eye] = data
                st.session_state.vf_results = results
                st.session_state.vf_just_finished = eye
                st.rerun()
    elif not both:
        other = "OS" if eye == "OD" else "OD"
        st.warning(
            f"{eye} complete. Now cover your {'RIGHT' if eye == 'OD' else 'LEFT'} eye "
            f"to test the {other} eye."
        )
        if st.button(f"Test {other} eye now →", key=f"vf_test_{other}", use_container_width=True):
            st.session_state.vf_eye = other
            st.rerun()
    else:
        st.info("Both eyes complete.")
        if "p_vf" not in st.session_state:
            st.session_state.p_vf = _compute_pvf_from_results(results)
        st.write(f"Estimated **P_vf** from visual field: **{st.session_state.p_vf:.3f}**")
        if st.button("Proceed to OCT & fundus upload →", key="vf_to_oct", use_container_width=True):
            st.session_state.step = 1
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ===========================================================================
# STEP 2 — OCT & fundus upload
# ===========================================================================
def step_oct():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📊 Step 2 · OCT results & fundus image</div>', unsafe_allow_html=True)
    st.write(
        "Provide OCT RNFL thickness (µm) for the five quadrants, and optionally upload "
        "a fundus image for a basic quality / cup-to-disc check."
    )

    c1, c2 = st.columns(2)
    oct_vals = {}
    with c1:
        st.caption("OCT RNFL thickness (µm)")
        oct_vals["Mean"] = st.number_input("Mean RNFL", min_value=0.0, max_value=250.0,
                                           value=float(st.session_state.oct_vals["Mean"]), step=1.0)
        oct_vals["S"] = st.number_input("Superior (S)", min_value=0.0, max_value=250.0,
                                        value=float(st.session_state.oct_vals["S"]), step=1.0)
        oct_vals["N"] = st.number_input("Nasal (N)", min_value=0.0, max_value=250.0,
                                        value=float(st.session_state.oct_vals["N"]), step=1.0)
    with c2:
        oct_vals["I"] = st.number_input("Inferior (I)", min_value=0.0, max_value=250.0,
                                        value=float(st.session_state.oct_vals["I"]), step=1.0)
        oct_vals["T"] = st.number_input("Temporal (T)", min_value=0.0, max_value=250.0,
                                        value=float(st.session_state.oct_vals["T"]), step=1.0)
    st.session_state.oct_vals = oct_vals

    st.divider()
    st.caption("Fundus image (optional quality check)")
    fundus = st.file_uploader("Upload fundus photo (jpg/png)", type=["jpg", "jpeg", "png"], key="fundus")
    if fundus is not None:
        st.session_state.fundus_file = fundus
        img = Image.open(fundus)
        st.image(img, caption="Uploaded fundus", use_container_width=True)
        # basic quality heuristic via PIL (luminance variance as a sharpness proxy)
        arr = np.asarray(img.convert("L"), dtype=np.float32)
        score = float(arr.std())
        st.session_state.fundus_quality = {"std": score, "ok": score > 30.0}
        q = st.session_state.fundus_quality
        if q["ok"]:
            st.success(f"Image quality acceptable (contrast std = {q['std']:.1f}).")
        else:
            st.warning(
                "Low image quality / possibly hazy (low contrast). Clinician review "
                "recommended before relying on image-derived signals."
            )

    # flag very thin RNFL
    thin = [q for q, v in oct_vals.items() if v < 60.0]
    if thin:
        st.warning(f"Thin RNFL quadrants: {', '.join(thin)} (< 60 µm) — glaucoma-suspect pattern.")

    st.markdown('</div>', unsafe_allow_html=True)
    nav()


# ===========================================================================
# STEP 3 — Clinical risk factor form
# ===========================================================================
def step_clinical():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📋 Step 3 · Clinical risk factors</div>', unsafe_allow_html=True)
    st.write("Complete the patient risk-factor form. These feed the clinical risk model (P_risk).")

    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=st.session_state.clinical.get("age", 55), step=1)
        gender = st.selectbox("Gender", ["Male", "Female"], index=0 if st.session_state.clinical.get("gender") == "Male" else 1)
        iop = st.number_input("IOP (mmHg)", min_value=0.0, max_value=80.0, value=st.session_state.clinical.get("iop", 16.0), step=0.5)
    with c2:
        pachymetry = st.number_input("Pachymetry / CCT (µm)", min_value=300.0, max_value=650.0, value=st.session_state.clinical.get("pachymetry", 545.0), step=5.0)
        axial_length = st.number_input("Axial length (mm)", min_value=15.0, max_value=35.0, value=st.session_state.clinical.get("axial_length", 24.0), step=0.1)
        refractive = st.number_input("Refractive error, spherical equiv. (D)", min_value=-20.0, max_value=20.0, value=st.session_state.clinical.get("refractive", 0.0), step=0.25)

    st.session_state.clinical = {
        "age": age, "gender": gender, "iop": iop,
        "pachymetry": pachymetry, "axial_length": axial_length, "refractive": refractive,
    }

    flags = []
    if iop > IOP_NORMAL_MAX:
        flags.append(f"Elevated IOP ({iop} mmHg > {IOP_NORMAL_MAX})")
    if pachymetry < 500:
        flags.append(f"Thin cornea ({pachymetry:.0f} µm) — IOP may be underestimated")
    if axial_length > 26.0:
        flags.append(f"Long axial length ({axial_length} mm) — myopia risk factor")
    if refractive < -6.0:
        flags.append(f"High myopia ({refractive} D)")
    for f_ in flags:
        st.warning(f"⚠ {f_}")

    st.markdown('</div>', unsafe_allow_html=True)
    nav(disabled_next=False)


# ===========================================================================
# STEP 4 — Risk score dashboard
# ===========================================================================
def _build_feature_vectors():
    vf = st.session_state.vf_map
    vf_features = {f"vf_{p}": float(vf[p]) for p in VF_POINTS}
    vf_arr = np.array([vf[p] for p in VF_POINTS], dtype=float)
    mask = vf_arr == -1
    clean = np.where(mask, np.nan, vf_arr)
    vf_features.update({
        "vf_mean": float(np.nanmean(clean)),
        "vf_std": float(np.nanstd(clean)),
        "vf_min": float(np.nanmin(clean)),
        "vf_max": float(np.nanmax(clean)),
        "vf_n_depressed": int(np.nansum(clean < 10.0)),
        "vf_n_blindspot": int(mask.sum()),
    })

    oct_features = {f"oct_{k.lower()}": float(v) for k, v in st.session_state.oct_vals.items()}

    clin = st.session_state.clinical
    gender_num = 1.0 if clin["gender"] == "Female" else 0.0
    iop_adj = clin["iop"] + 0.02 * (clin["pachymetry"] - 545.0)
    clinical_features = {
        "clin_age": float(clin["age"]),
        "clin_gender": gender_num,
        "clin_iop": float(clin["iop"]),
        "clin_cct": float(clin["pachymetry"]),
        "clin_iop_cct_adj": float(iop_adj),
        "clin_pachymetry": float(clin["pachymetry"]),
        "clin_axial_length": float(clin["axial_length"]),
        "clin_spherical_equiv": float(clin["refractive"]),
        "clin_astigmatism": 0.0,
    }
    return vf_features, oct_features, clinical_features


def step_dashboard():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📈 Step 4 · Glaucoma risk-score dashboard</div>', unsafe_allow_html=True)

    vf_feats, oct_feats, clin_feats = _build_feature_vectors()

    # --- compute modality probabilities ------------------------------------
    # Prefer P_vf from the live 24-2 VF test (Step 1) if available.
    if st.session_state.get("p_vf") is not None:
        p_vf = float(st.session_state.p_vf)
    else:
        try:
            p_vf = predict_vf(vf_feats)
        except Exception as e:
            st.error(f"Visual-field model error: {e}")
            p_vf = None
    try:
        p_oct = predict_oct(oct_feats)
    except Exception as e:
        st.error(f"OCT model error: {e}")
        p_oct = None
    try:
        p_risk = predict_risk(clin_feats)
    except Exception as e:
        st.error(f"Clinical model error: {e}")
        p_risk = None

    result = fusion_score(p_vf=p_vf, p_oct=p_oct, p_risk=p_risk, weights=FUSION_WEIGHTS)
    st.session_state.result = result

    # --- top-line KPI ------------------------------------------------------
    score = result["risk_score"]
    band = result["risk_band"]
    color = band_color(band)

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        f'<div class="stat"><div class="stat-value" style="color:{color}">'
        f'{score if score is not None else "—"}</div>'
        f'<div class="stat-label">Glaucoma risk score (0–100)</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="stat"><div class="stat-value" style="color:{color}">{band}</div>'
        f'<div class="stat-label">Risk band</div></div>', unsafe_allow_html=True,
    )
    used = ", ".join(result["modalities_used"]) if result["modalities_used"] else "none"
    k3.markdown(
        f'<div class="stat"><div class="stat-value">{len(result["modalities_used"])}</div>'
        f'<div class="stat-label">Modalities used ({used})</div></div>', unsafe_allow_html=True,
    )
    st.info(result["message"])

    # --- per-modality breakdown -------------------------------------------
    st.subheader("Per-modality breakdown")
    if result["breakdown"]:
        rows = []
        labels = {"vf": "Visual field (P_vf)", "oct": "OCT RNFL (P_oct)", "risk": "Clinical risk (P_risk)"}
        for m, b in result["breakdown"].items():
            rows.append({
                "Modality": labels[m],
                "Probability": f"{b['probability']*100:.1f}%",
                "Weight": f"{b['weight']:.2f}",
                "Contribution": f"{b['contribution_percent']:.1f}%",
            })
        st.table(pd.DataFrame(rows))

        # contribution bar
        chart_data = pd.DataFrame({
            "Modality": [labels[m] for m in result["breakdown"]],
            "Contribution (%)": [b["contribution_percent"] for b in result["breakdown"].values()],
        })
        st.bar_chart(chart_data.set_index("Modality"))
    else:
        st.caption("No modality scores available.")

    # --- clinical flags ----------------------------------------------------
    clin = st.session_state.clinical
    with st.expander("Clinical risk-factor summary"):
        st.write({
            "Age": clin.get("age"),
            "Gender": clin.get("gender"),
            "IOP": clin.get("iop"),
            "CCT (µm)": clin.get("pachymetry"),
            "Axial length (mm)": clin.get("axial_length"),
            "Refractive (D)": clin.get("refractive"),
        })
        st.caption(
            "Note: Models A (VF) and B (OCT) were trained on progression within an "
            "all-glaucoma cohort; Model C (clinical) was trained as a glaucoma-vs-healthy "
            "detector on PAPILA. This is a decision-support aid, not a diagnosis."
        )

    st.markdown('</div>', unsafe_allow_html=True)
    nav()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def main():
    header()
    stepper()
    if st.session_state.step == 0:
        step_visual_field()
    elif st.session_state.step == 1:
        step_oct()
    elif st.session_state.step == 2:
        step_clinical()
    else:
        step_dashboard()


if __name__ == "__main__":
    main()
