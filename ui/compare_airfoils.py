"""AeroLab - Design Lab: compare two airfoils."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.airfoil import naca4, properties, repanel
from core.analysis2d import analyse
from core.panel2d import PanelSolver
from ui import theme as T
from ui.design_views import _flow_conditions, _init, _line, _polar, _show
from ui.theme import C

SAVED = {"From CAD": "airfoil_cad", "Uploaded .dat": "airfoil_upload", "Inverse design": "airfoil_designed"}
COLORS = (C["cyan"], C["amber"])


def _pick(column, side, default):
    options = ["NACA 4-digit"] + [label for label, key in SAVED.items() if key in st.session_state]
    key = f"k_cf_src{side}"
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    with column:
        source = st.selectbox(f"Airfoil {side}", options, key=key)
        if source != "NACA 4-digit":
            return st.session_state[SAVED[source]]
        code = st.text_input(f"Airfoil {side}: four digits", max_chars=4, key=_init(f"k_cf_code{side}", default))
        try:
            return f"NACA {code}", repanel(naca4(code))
        except ValueError as err:
            st.error(str(err))
            return None


def summary(data):
    """Headline numbers from a polar."""
    cl, cd, alpha = data["cl"], data["cd"], data["alpha"]
    top = int(np.argmax(cl))
    ratio = np.where(cd > 0, cl / cd, np.nan)
    best = int(np.nanargmax(ratio))
    rising = slice(0, top + 1)
    zero = float(np.interp(0.0, cl[rising], alpha[rising])) if cl[0] < 0 < cl[top] else np.nan
    return dict(cl_max=float(cl[top]), alpha_cl_max=float(alpha[top]), cd_min=float(np.min(cd)),
                ld_max=float(ratio[best]), alpha_ld=float(alpha[best]), alpha_zero=zero,
                cm0=float(np.interp(0.0, alpha, data["cm"])), at_end=top == len(cl) - 1)


def render_compare_airfoils():
    T.hero("Design lab", "Compare Airfoils", "Two airfoils under identical flow conditions.")
    left, right = st.columns(2)
    first = _pick(left, "A", "2412")
    second = _pick(right, "B", "0012")
    with st.expander("Flow conditions", expanded=True):
        conditions = _flow_conditions()
    if first is None or second is None or conditions is None:
        return
    fluid, speed, chord = conditions
    re, mach = fluid.reynolds(speed, chord), fluid.mach(speed)
    st.caption(f"Reynolds number {re:,.0f}, Mach {mach:.3f}")
    if not 1e4 <= re <= 2e8 or mach > 0.7:
        st.error("Supported range: Reynolds number 10,000 to 200 million and Mach up to 0.7.")
        return
    pair = [(f"A: {first[0]}", first[1]), (f"B: {second[0]}", second[1])]
    polars = [_polar(p, -10.0, 15.0, 0.5, re, mach, 1.0, 1.0) for _, p in pair]
    shapes = [properties(p) for _, p in pair]
    stats = [summary(d) for d in polars]
    labels = [n for n, _ in pair]

    T.section("Shapes")
    fig = go.Figure([_line(p[:, 0], p[:, 1], n, c) for (n, p), c in zip(pair, COLORS)])
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    _show(fig, "x / c", "y / c", "", 320)

    def row(label, values, fmt, high=None):
        best = None
        if high is not None and np.isfinite(values).all() and fmt.format(values[0]) != fmt.format(values[1]):
            best = int(np.argmax(values) if high else np.argmin(values))
        return (label, [fmt.format(v) if np.isfinite(v) else "–" for v in values], best)

    T.section("Head to head", "highlight = the more favourable value")
    T.table(labels, [
        row("Thickness (% chord)", [s["thickness"] * 100 for s in shapes], "{:.1f}"),
        row("Camber (% chord)", [s["camber"] * 100 for s in shapes], "{:.1f}"),
        row("Highest Cl, −10° to 15°", [s["cl_max"] for s in stats], "{:.3f}", True),
        row("Angle of highest Cl (°)", [s["alpha_cl_max"] for s in stats], "{:.1f}"),
        row("Zero-lift angle (°)", [s["alpha_zero"] for s in stats], "{:.1f}"),
        row("Lowest Cd", [s["cd_min"] for s in stats], "{:.5f}", False),
        row("Best L/D", [s["ld_max"] for s in stats], "{:.1f}", True),
        row("Angle of best L/D (°)", [s["alpha_ld"] for s in stats], "{:.1f}"),
        row("Cm at 0°", [s["cm0"] for s in stats], "{:.4f}"),
    ])
    if any(s["at_end"] for s in stats):
        st.caption("A highest Cl at 15° means lift was still rising at the end of the range.")

    plots = [("alpha", "cl", "α (deg)", "Cl", "Lift curve"), ("alpha", "cd", "α (deg)", "Cd", "Drag"),
             ("alpha", "cm", "α (deg)", "Cm", "Moment"), ("alpha", "l_over_d", "α (deg)", "L/D", "Efficiency"),
             ("cd", "cl", "Cd", "Cl", "Drag polar")]
    columns = st.columns(2)
    for i, (xk, yk, xt, yt, title) in enumerate(plots):
        with columns[i % 2]:
            _show(go.Figure([_line(d[xk], d[yk], n, c) for d, n, c in zip(polars, labels, COLORS)]), xt, yt, title)

    T.section("At one angle of attack")
    alpha = st.slider("Angle of attack (deg)", -10.0, 15.0, step=0.5, key=_init("k_cf_alpha", 4.0))
    results = [analyse(PanelSolver(p), alpha, re, mach, gamma=fluid.gamma) for _, p in pair]
    T.table(labels, [row("Cl", [r["cl"] for r in results], "{:.3f}", True),
                     row("Cd", [r["cd"] for r in results], "{:.5f}", False),
                     row("L/D", [r["l_over_d"] for r in results], "{:.1f}", True),
                     row("Cm", [r["cm"] for r in results], "{:.4f}")])
    fig = go.Figure()
    for r, n, c in zip(results, labels, COLORS):
        mid, cp = r["mid"], r["cp"]
        fig.add_trace(_line(mid[:, 0], cp, n, c))
    fig.update_yaxes(autorange="reversed")
    _show(fig, "x / c", "Cp (negative up)", f"Pressure at {alpha:g}°", 420)
    frame = pd.concat([pd.DataFrame(d).assign(airfoil=n) for d, n in zip(polars, labels)])
    st.download_button("Download comparison (CSV)", data=frame.to_csv(index=False),
                       file_name="aerolab_airfoil_comparison.csv", mime="text/csv")
