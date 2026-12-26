"""
Medical-grade design tokens for the glaucoma detection app.

A calm, clinical palette: deep navy + teal accents on a near-white background,
with semantic status colors (low / moderate / high risk). Intended to be
injected into Streamlit via custom CSS.
"""

PALETTE = {
    # Brand
    "navy": "#0f2b46",        # primary / headers
    "navy_soft": "#16406b",
    "teal": "#1b9aaa",        # accent / primary actions
    "teal_soft": "#d9edf2",

    # Backgrounds
    "bg": "#f7f9fc",          # page background
    "card": "#ffffff",        # card background
    "border": "#d7dde5",      # subtle borders

    # Text
    "ink": "#1f2a37",         # body text
    "muted": "#6b7a8c",       # secondary text

    # Semantic risk bands
    "low": "#2ecc71",
    "moderate": "#f1c40f",
    "high": "#e74c3c",
    "unknown": "#95a5a6",
}

CSS = f"""
<style>
:root{{
  --navy:{PALETTE['navy']};
  --navy-soft:{PALETTE['navy_soft']};
  --teal:{PALETTE['teal']};
  --teal-soft:{PALETTE['teal_soft']};
  --bg:{PALETTE['bg']};
  --card:{PALETTE['card']};
  --border:{PALETTE['border']};
  --ink:{PALETTE['ink']};
  --muted:{PALETTE['muted']};
}}
html, body, [data-testid="stAppViewContainer"] {{
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}
[data-testid="stHeader"] {{ background: var(--navy) !important; }}
.block-container {{ padding-top: 1.2rem; max-width: 1000px; }}
h1, h2, h3 {{ color: var(--navy) !important; }}
/* Cards */
.card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.25rem 1.5rem;
  box-shadow: 0 4px 14px rgba(15,43,70,0.06);
  margin-bottom: 1.2rem;
}}
.card-title {{
  font-size: 1.05rem; font-weight: 700; color: var(--navy);
  letter-spacing: 0.2px; margin-bottom: 0.5rem; display:flex; align-items:center; gap:0.5rem;
}}
/* KPI stat tile */
.stat {{
  background: var(--card); border:1px solid var(--border); border-radius:12px;
  padding: 1rem 1.25rem; text-align:center;
}}
.stat-value {{
  font-size: 2.1rem; font-weight: 800; color: var(--navy);
}}
.stat-label {{
  font-size: 0.82rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px;
}}
/* Progress / risk chip */
.chip {{
  display:inline-flex; align-items:center; gap:0.45rem;
  border-radius: 999px; padding: 0.25rem 0.85rem; font-weight:700; font-size:0.85rem;
}}
/* Stepper */
.stepper {{ display:flex; gap:0.5rem; margin-bottom: 1.5rem; }}
.step {{
  flex:1; height: 8px; border-radius: 4px; background: var(--border);
  position: relative;
}}
.step.done {{ background: var(--teal); }}
.step.current {{ background: var(--navy); }}
.step-label {{
  font-size:0.78rem; color: var(--muted); text-align:center; margin-top:0.35rem;
}}
/* Buttons */
div[data-testid="stButton"] > button {{
  background: var(--navy) !important; color: white !important;
  border: none !important; border-radius: 8px !important; padding: 0.55rem 1.2rem !important;
  font-weight: 700 !important; width: 100%;
}}
div[data-testid="stButton"] > button:hover {{ filter: brightness(1.08); }}
/* Sidebar */
[data-testid="stSidebar"] {{ background: var(--navy) !important; }}
[data-testid="stSidebar"] * {{ color: white !important; }}
</style>
"""

def band_color(band: str) -> str:
    return {
        "Low": PALETTE["low"],
        "Moderate": PALETTE["moderate"],
        "High": PALETTE["high"],
        "Unknown": PALETTE["unknown"],
    }.get(band, PALETTE["unknown"])
