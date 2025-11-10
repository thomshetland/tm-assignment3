# app.py
# Streamlit — Tsetlin LA Stationary Distribution (8 states)
# Run: pip install streamlit plotly
#      streamlit run app.py

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from dataclasses import dataclass
from typing import List


# ------------------------------
# Math: exact formula from your slide
# ------------------------------
@dataclass
class Params:
    s: float
    p_y: float
    p_l_given_y: float
    p_not_l_given_not_y: float

    @property
    def p_not_y(self) -> float:
        return 1.0 - self.p_y

    @property
    def A(self) -> float:
        # A = P(L|Y)P(Y) + P(¬L|¬Y)P(¬Y)
        return self.p_l_given_y * self.p_y + self.p_not_l_given_not_y * self.p_not_y


def stationary_distribution(prm: Params) -> np.ndarray:
    """Stationary distribution π₁..π₈ (normalized)."""
    P_Y   = prm.p_y
    P_LY  = prm.p_l_given_y
    PnL_Y = 1 - prm.p_l_given_y
    s     = prm.s
    A     = prm.A

    # EXACTLY as per your provided calculation:
    pi1 = (P_Y**4) *            (PnL_Y**7)
    pi2 = (P_Y**3) *            (PnL_Y**6) *    (s**1) * (A)
    pi3 = (P_Y**2) *            (PnL_Y**5) *    (s**2) * (A**2)
    pi4 = (P_Y**1) *            (PnL_Y**4) *    (s**3) * (A**3)
    pi5 =                       (PnL_Y**3) *    (s**4) * (A**4)
    pi6 =           (P_LY**1) * (PnL_Y**2) *    (s**5) * (A**4)
    pi7 =           (P_LY**2) * (PnL_Y**1) *    (s**6) * (A**4)
    pi8 =           (P_LY**3) *                 (s**7) * (A**4)

    pis = np.array([pi1, pi2, pi3, pi4, pi5, pi6, pi7, pi8], dtype=float)
    pis_sum = pis.sum()
    if pis_sum == 0 or not np.isfinite(pis_sum):
        return np.full(8, 1/8.0)
    return pis / pis_sum


# ------------------------------
# Styling
# ------------------------------
st.set_page_config(
    page_title="Tsetlin LA — Stationary Distribution",
    page_icon="🧠",
    layout="wide",
)

# Animated gradient background + glass card
st.markdown("""
<style>
/* Background gradient animation */
.stApp {
  background: linear-gradient(120deg, #0f172a, #1e293b, #111827);
  background-size: 300% 300%;
  animation: moveBg 18s ease infinite;
}
@keyframes moveBg {
  0% { background-position: 0% 50%;}
  50% { background-position: 100% 50%;}
  100% { background-position: 0% 50%;}
}

/* Glass card */
.block-container {
  padding-top: 2rem;
}
.glass {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.12);
  box-shadow: 0 20px 40px rgba(0,0,0,0.35);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-radius: 20px;
  padding: 24px 24px 12px 24px;
}

/* Headings */
h1, h2, h3 { color: #E5E7EB !important; }
p, label, span, .stMarkdown, .stMetricDelta, .css-q8sbsg { color: #cbd5e1 !important; }

/* Slider value bubble */
.css-1r6slb0, .stSlider { color: #e2e8f0 !important; }

/* Buttons */
.stButton>button {
  color: #0b1020;
  background: linear-gradient(135deg, #A7F3D0 0%, #60A5FA 100%);
  border: none;
  border-radius: 12px;
  padding: 0.55rem 0.9rem;
  font-weight: 700;
  box-shadow: 0 8px 22px rgba(0,0,0,0.25);
}
.stButton>button:hover {
  filter: brightness(1.06);
  transform: translateY(-1px);
}

/* Preset chips */
.preset {
  display: inline-block; margin-right: 8px; margin-bottom: 8px;
}
.preset button {
  background: rgba(255,255,255,0.12) !important;
  color: #e5e7eb !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  border-radius: 999px !important;
  padding: 6px 12px !important; font-weight: 600 !important;
}
.preset button:hover { background: rgba(255,255,255,0.2) !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='glass'>", unsafe_allow_html=True)
st.title("🧠 Tsetlin Machine — Stationary Distribution (8 States)")
st.markdown("Drag the sliders. The bars respond **instantly** with soft animations.")

# ------------------------------
# Controls (left) & Chart (right)
# ------------------------------
left, right = st.columns([0.6, 1.4], gap="large")

with left:
    st.subheader("Parameters")

    # Preset chips
    c1, c2, c3, c4, c5 = st.columns(5)
    presets = {
        "Balanced":       dict(s=12.0, p_y=0.5,  p_l_y=0.5,  p_nl_ny=0.5),
        "Strict s":       dict(s=22.0, p_y=0.3,  p_l_y=0.2,  p_nl_ny=0.9),
        "Rare Y":         dict(s=15.0, p_y=0.1,  p_l_y=0.6,  p_nl_ny=0.95),
        "Noisy ¬Y":       dict(s=10.0, p_y=0.4,  p_l_y=0.5,  p_nl_ny=0.55),
        "Deterministic":  dict(s=25.0, p_y=0.9,  p_l_y=0.95, p_nl_ny=0.95),
    }
    selected = st.session_state.get("preset_selected", None)

    with c1:
        if st.button("Balanced", key="p1"): st.session_state.preset_selected = "Balanced"
    with c2:
        if st.button("Strict s", key="p2"): st.session_state.preset_selected = "Strict s"
    with c3:
        if st.button("Rare Y", key="p3"): st.session_state.preset_selected = "Rare Y"
    with c4:
        if st.button("Noisy ¬Y", key="p4"): st.session_state.preset_selected = "Noisy ¬Y"
    with c5:
        if st.button("Deterministic", key="p5"): st.session_state.preset_selected = "Deterministic"

    if st.session_state.get("preset_selected"):
        preset_vals = presets[st.session_state.preset_selected]
    else:
        preset_vals = dict(s=15.0, p_y=0.18, p_l_y=0.07, p_nl_ny=0.99)

    # Sliders — Streamlit is live/instant by default while dragging
    s = st.slider("Specificity (s)", 1.0, 25.0, float(preset_vals["s"]), 0.1)
    p_y = st.slider("P(Y)", 0.0, 1.0, float(preset_vals["p_y"]), 0.01)
    p_l_y = st.slider("P(L | Y)", 0.0, 1.0, float(preset_vals["p_l_y"]), 0.01)
    p_nl_ny = st.slider("P(¬L | ¬Y)", 0.0, 1.0, float(preset_vals["p_nl_ny"]), 0.01)

    # Inline KPIs
    st.markdown("#### Quick Stats")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("A = P(L|Y)P(Y)+P(¬L|¬Y)P(¬Y)", f"{(p_l_y*p_y + p_nl_ny*(1-p_y)):.3f}")
    k2.metric("P(¬L|Y)", f"{(1-p_l_y):.3f}")
    k3.metric("P(¬Y)", f"{(1-p_y):.3f}")
    k4.metric("Σπᵢ", "1.000", delta="normalized")

with right:
    # Compute distribution and figure
    prm = Params(s=s, p_y=p_y, p_l_given_y=p_l_y, p_not_l_given_not_y=p_nl_ny)
    dist = stationary_distribution(prm)

    bars_color_light = [
        "#9AE6B4","#86EFAC","#7DD3FC","#93C5FD",
        "#C4B5FD","#F0ABFC","#FDBA74","#FCA5A5"
    ]
    bars_color_dark = [
        "#10B981","#22C55E","#0EA5E9","#3B82F6",
        "#8B5CF6","#D946EF","#F59E0B","#EF4444"
    ]

    # Toggle to switch palette (purely cosmetic)
    dark_palette = st.toggle("Use vivid palette", value=True)
    bar_colors = bars_color_dark if dark_palette else bars_color_light

    fig = go.Figure()
    fig.add_bar(
        x=list(range(1, 9)),
        y=dist,
        marker=dict(color=bar_colors, line=dict(color="rgba(255,255,255,0.25)", width=0.5)),
        hovertemplate="State %{x}<br>π = %{y:.5f}<extra></extra>"
    )

    # Divider + labels
    fig.add_shape(
        type="line", x0=4.5, x1=4.5, y0=0, y1=1,
        xref="x", yref="paper", line=dict(dash="dash", width=1.2, color="rgba(255,255,255,0.45)")
    )
    fig.add_annotation(x=2.25, y=1.04, text="<b>Forgotten</b>", showarrow=False,
                       font=dict(size=14, color="rgba(255,255,255,0.75)"))
    fig.add_annotation(x=6.5,  y=1.04, text="<b>Memorized</b>", showarrow=False,
                       font=dict(size=14, color="rgba(255,255,255,0.75)"))

    fig.update_layout(
        title=dict(text="Stationary Distribution Across 8 States", x=0.02, y=0.95,
                   font=dict(size=20, color="#E5E7EB")),
        xaxis_title="State",
        yaxis_title="Stationary Probability",
        yaxis=dict(range=[0, 1.0], gridcolor="rgba(255,255,255,0.08)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        bargap=0.15,
        template="plotly_dark",
        height=480,
        margin=dict(l=20, r=20, t=60, b=20),
        transition={"duration": 150, "easing": "cubic-in-out"},  # soft animation
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Normalized π values")
    st.dataframe(
        {"State": list(range(1, 9)), "πᵢ": np.round(dist, 6)},
        hide_index=True,
        use_container_width=True
    )

st.markdown("</div>", unsafe_allow_html=True)
