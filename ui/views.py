"""
AeroLab - page views.

Each render_* function draws one page. They all receive an `Inputs` object that
holds the sidebar controls.
"""
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.aero import (G0, MACH_LIMIT, best_glide, cl_max, compute_flight_state,
                       drag_coefficient, lift_coefficient, mach_limit_speed,
                       sweep_airspeed, sweep_alpha)
from core.airflow import build_airflow_html
from ui.airflow_custom import render_custom_flow
from core.flight import characteristic_speeds, level_flight, level_flight_sweep
from data.aircraft import AIRCRAFT, Aircraft
from ui import theme as T
from ui.missile_view import show_missile_viewer
from ui.theme import C, SERIES

VIEWER_HEIGHT = 700


@dataclass
class Inputs:
    ac: Aircraft
    airspeed: float
    altitude: float
    alpha: float
    wing_area: float
    mass: float
    bank: float


def _fmt(x, d=1):
    return f"{x:,.{d}f}"


def _marker(color, size=11):
    return dict(color="#ffffff", size=size, line=dict(color=color, width=2.5))


# =====================================================================
#  OVERVIEW
# =====================================================================
def _fig_airspeed(df, res, inp):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Lift", "Drag"), horizontal_spacing=0.09)
    x = df["Airspeed (m/s)"]
    fig.add_trace(go.Scatter(x=x, y=df["Lift (N)"] / 1000, name="Lift", line=dict(color=C["cyan"], width=3),
                             hovertemplate="%{y:,.1f} kN"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=df["Drag (N)"] / 1000, name="Drag", line=dict(color=C["amber"], width=3),
                             hovertemplate="%{y:,.1f} kN"), 1, 2)
    fig.add_trace(go.Scatter(x=[inp.airspeed], y=[res.lift_n / 1000], mode="markers", name="Operating point",
                             marker=_marker(C["cyan"]), hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=[inp.airspeed], y=[res.drag_n / 1000], mode="markers", showlegend=False,
                             marker=_marker(C["amber"]), hoverinfo="skip"), 1, 2)
    v_mach = mach_limit_speed(inp.altitude)
    if v_mach < x.max():
        for col in (1, 2):
            fig.add_vrect(x0=v_mach, x1=x.max(), fillcolor=C["amber"], opacity=0.07, line_width=0, row=1, col=col)
    fig.update_annotations(font=dict(size=12, color="#cfe0ff"))
    fig.update_xaxes(title_text="Airspeed (m/s)")
    fig.update_yaxes(title_text="Lift (kN)", row=1, col=1)
    fig.update_yaxes(title_text="Drag (kN)", row=1, col=2)
    return T.style_fig(fig, 380)


def _fig_alpha(df, res, inp):
    ac = inp.ac
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Lift coefficient", "Lift-to-drag ratio"), horizontal_spacing=0.09)
    x = df["Angle of attack (deg)"]
    fig.add_trace(go.Scatter(x=x, y=df["CL"], name="CL", line=dict(color=C["cyan"], width=3),
                             hovertemplate="%{y:.3f}"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=df["L/D"], name="L/D", line=dict(color=C["amber"], width=3),
                             hovertemplate="%{y:.2f}"), 1, 2)
    fig.add_trace(go.Scatter(x=[inp.alpha], y=[res.cl], mode="markers", name="Operating point",
                             marker=_marker(C["cyan"]), hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=[inp.alpha], y=[res.l_over_d], mode="markers", showlegend=False,
                             marker=_marker(C["amber"]), hoverinfo="skip"), 1, 2)
    for col in (1, 2):
        fig.add_vline(x=ac.alpha_stall_deg, line_dash="dash", line_color=C["red"], line_width=1.2, row=1, col=col)
    fig.update_annotations(font=dict(size=12, color="#cfe0ff"))
    fig.update_xaxes(title_text="Angle of attack (deg)")
    fig.update_yaxes(title_text="CL", row=1, col=1)
    fig.update_yaxes(title_text="L/D", row=1, col=2)
    return T.style_fig(fig, 380)


def _fig_polar(res, inp):
    ac = inp.ac
    a = np.linspace(-5, ac.alpha_stall_deg, 120)
    cl = lift_coefficient(a, ac)
    cd = drag_coefficient(cl, ac)
    cl_star, ld_max = best_glide(ac)
    cd_star = 2 * ac.cd0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cd, y=cl, name="Drag polar", line=dict(color=C["cyan"], width=3),
                             hovertemplate="CD %{x:.4f}  CL %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, cd_star * 1.7], y=[0, cl_star * 1.7], name="Best L/D tangent", mode="lines",
                             line=dict(color=C["green"], width=1.5, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[cd_star], y=[cl_star], mode="markers", name=f"Best L/D = {ld_max:.1f}",
                             marker=dict(color=C["green"], size=12, symbol="diamond")))
    if inp.alpha <= ac.alpha_stall_deg:
        fig.add_trace(go.Scatter(x=[res.cd], y=[res.cl], mode="markers", name="Operating point",
                                 marker=_marker(C["amber"], 12)))
    fig.update_xaxes(title_text="Drag coefficient CD", rangemode="tozero")
    fig.update_yaxes(title_text="Lift coefficient CL")
    fig.update_layout(hovermode="closest")
    return T.style_fig(fig, 400)


def render_overview(inp: Inputs):
    ac = inp.ac
    res = compute_flight_state(ac, inp.airspeed, inp.altitude, inp.alpha, inp.wing_area)
    atm = res.atmosphere
    _, ld_max = best_glide(ac)
    T.hero("Flight condition", "Overview",
           "Lift, drag and efficiency at the flight condition set in the sidebar.",
           chips=[("Aircraft", ac.short), ("Speed", f"{inp.airspeed:.0f} m/s"),
                  ("Altitude", f"{inp.altitude:,.0f} m"), ("Mach", f"{res.mach:.2f}"),
                  ("AoA", f"{inp.alpha:.1f}\u00b0"), ("Wing", f"{inp.wing_area:.1f} m\u00b2")])
    st.caption(f"{ac.name}: {ac.role}. {ac.note}")

    if res.is_stalled:
        T.callout("warn", "<b>Beyond the illustrative stall angle.</b> The model reduces lift here; "
                          "real post-stall behavior is far more complex.")
    if res.mach > MACH_LIMIT:
        T.callout("warn", f"<b>Mach {res.mach:.2f}.</b> This is transonic or supersonic. The model has no "
                          "compressibility or wave drag, so these numbers are optimistic.")

    T.section("Aerodynamic forces")
    T.kpi_row([
        T.kpi("Lift", _fmt(res.lift_n / 1000), "kN", f"carries {res.lift_n / G0 / 1000:.1f} t of weight", "accent"),
        T.kpi("Drag", _fmt(res.drag_n / 1000), "kN", f"{res.drag_n / res.lift_n * 100:.1f}% of lift", "warn"),
        T.kpi("Lift-to-drag", f"{res.l_over_d:.2f}", "", f"model maximum {ld_max:.1f}", "ok"),
    ])
    T.kpi_row([
        T.kpi("Lift coefficient", f"{res.cl:.3f}", "", f"CLmax {cl_max(ac):.2f}"),
        T.kpi("Drag coefficient", f"{res.cd:.4f}", "", f"CD0 {ac.cd0:.3f}"),
        T.kpi("Dynamic pressure", _fmt(res.dynamic_pressure_pa / 1000, 2), "kPa", "q = \u00bd\u03c1V\u00b2"),
        T.kpi("Mach number", f"{res.mach:.2f}", "", "model valid below 0.8", "ok" if res.mach <= MACH_LIMIT else "warn"),
    ])

    T.section("Atmosphere", "International Standard Atmosphere at this altitude")
    T.kpi_row([
        T.kpi("Air density", f"{atm.density:.4f}", "kg/m\u00b3", tone="violet"),
        T.kpi("Pressure", _fmt(atm.pressure_pa / 1000, 1), "kPa", tone="violet"),
        T.kpi("Temperature", _fmt(atm.temperature_k - 273.15, 1), "\u00b0C", tone="violet"),
        T.kpi("Speed of sound", _fmt(atm.speed_of_sound, 1), "m/s", tone="violet"),
    ])

    T.section("Charts", "The white dot is your current setting")
    t1, t2, t3 = st.tabs(["Lift & drag vs airspeed", "Coefficients vs angle of attack", "Drag polar"])
    with t1:
        df_v = sweep_airspeed(ac, inp.altitude, inp.alpha, inp.wing_area)
        T.show_fig(_fig_airspeed(df_v, res, inp))
        st.caption("Both forces grow with the square of airspeed because dynamic pressure is q = \u00bd\u03c1V\u00b2. "
                   "The amber band marks speeds beyond Mach 0.8, where the model is no longer trustworthy.")
        with st.expander("Data table"):
            st.dataframe(df_v.round(3))
    with t2:
        df_a = sweep_alpha(ac, inp.airspeed, inp.altitude, inp.wing_area)
        T.show_fig(_fig_alpha(df_a, res, inp))
        st.caption("Lift rises linearly with angle of attack until the illustrative stall angle (red dashed line), then falls.")
    with t3:
        T.show_fig(_fig_polar(res, inp))
        st.caption("The drag polar plots lift coefficient against drag coefficient. The tangent line from the origin "
                   "touches the curve at the best lift-to-drag point.")


# =====================================================================
#  LEVEL FLIGHT
# =====================================================================
def _speed_ruler(vmin, vmax, cs, v_op):
    """Pure-HTML ruler showing flyable speed range and key speeds."""
    def pct(v):
        return max(0.0, min(100.0, (v - vmin) / (vmax - vmin) * 100.0))
    p_stall, p_mach = pct(cs.stall), pct(cs.mach_limit)
    parts = ['<div style="position:relative;height:58px;margin:10px 6px 4px 6px">',
             '<div style="position:absolute;left:0;right:0;top:34px;height:12px;border-radius:6px;background:#16223c;overflow:hidden">',
             f'<div style="position:absolute;left:0;width:{p_stall:.2f}%;top:0;bottom:0;background:#7f1d1d"></div>',
             f'<div style="position:absolute;left:{p_stall:.2f}%;width:{max(p_mach - p_stall, 0):.2f}%;top:0;bottom:0;'
             'background:linear-gradient(90deg,#0e7490,#22d3ee)"></div>',
             f'<div style="position:absolute;left:{p_mach:.2f}%;right:0;top:0;bottom:0;background:#92400e"></div></div>']
    marks = [(cs.stall, "Stall", "#f87171"), (cs.best_power, "Best endurance", "#a78bfa"),
             (cs.best_ld, "Best L/D", "#34d399"), (cs.mach_limit, "Mach 0.8", "#fbbf24")]
    for v, _, color in marks:
        parts.append(f'<div style="position:absolute;left:{pct(v):.2f}%;top:30px;width:3px;height:20px;'
                     f'margin-left:-1px;background:{color}"></div>')
    # "You" label: shifts its anchor with position so it never leaves the ruler
    you = pct(v_op)
    parts.append(f'<div style="position:absolute;left:{you:.2f}%;top:0;transform:translateX(-{you:.2f}%);font-size:12px;'
                 f'font-weight:700;color:#fff;white-space:nowrap">You {v_op:.0f}</div>')
    parts.append(f'<div style="position:absolute;left:{you:.2f}%;top:22px;width:2px;height:30px;margin-left:-1px;'
                 'background:#fff"></div></div><div class="ruler-key">')
    # the other speeds are listed underneath, where they cannot overlap
    for v, label, color in marks:
        parts.append(f'<span style="color:{color}">&#9632; {label} <b>{v:.0f}</b></span>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    st.caption("Speeds in m/s. Red: below stall speed. Cyan: flyable in this model. Amber: beyond Mach 0.8.")


def _level_base(fig, df, cs, inp, lf):
    x = df["Airspeed (m/s)"]
    if cs.stall > x.min():
        fig.add_vrect(x0=x.min(), x1=min(cs.stall, x.max()), fillcolor=C["red"], opacity=0.10, line_width=0)
    if cs.mach_limit < x.max():
        fig.add_vrect(x0=cs.mach_limit, x1=x.max(), fillcolor=C["amber"], opacity=0.07, line_width=0)
    fig.add_vline(x=inp.airspeed, line_dash="dot", line_color="#ffffff", line_width=1.2)
    fig.update_xaxes(title_text="Airspeed (m/s)", range=[x.min(), x.max()])
    return fig


def _level_figs(df, cs, inp, lf):
    ac = inp.ac
    x = df["Airspeed (m/s)"]
    ok = lf.attainable
    figs = {}

    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=df["AoA required (deg)"], name="Required AoA", line=dict(color=C["cyan"], width=3),
                           hovertemplate="%{y:.2f}\u00b0"))
    f.add_hline(y=ac.alpha_stall_deg, line_dash="dash", line_color=C["red"], line_width=1.2,
                annotation_text="illustrative stall angle", annotation_font_size=10, annotation_font_color=C["red"])
    if ok:
        f.add_trace(go.Scatter(x=[inp.airspeed], y=[lf.alpha_required_deg], mode="markers", name="You",
                               marker=_marker(C["cyan"]), hoverinfo="skip"))
    f.update_yaxes(title_text="Angle of attack (deg)")
    f.update_layout(title_text="Angle of attack needed to stay level")
    figs["alpha"] = T.style_fig(_level_base(f, df, cs, inp, lf), 340, legend=False)

    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=df["Total drag (kN)"], name="Total", line=dict(color=C["cyan"], width=3),
                           hovertemplate="%{y:.2f} kN"))
    f.add_trace(go.Scatter(x=x, y=df["Parasite drag (kN)"], name="Parasite", line=dict(color=C["amber"], width=1.8, dash="dash"),
                           hovertemplate="%{y:.2f} kN"))
    f.add_trace(go.Scatter(x=x, y=df["Induced drag (kN)"], name="Induced", line=dict(color=C["violet"], width=1.8, dash="dash"),
                           hovertemplate="%{y:.2f} kN"))
    f.add_trace(go.Scatter(x=[cs.best_ld], y=[cs.drag_min_n / 1000], mode="markers", name="Minimum drag",
                           marker=dict(color=C["green"], size=12, symbol="diamond")))
    if ok:
        f.add_trace(go.Scatter(x=[inp.airspeed], y=[lf.drag_n / 1000], mode="markers", name="You",
                               marker=_marker(C["cyan"]), hoverinfo="skip"))
    f.update_yaxes(title_text="Drag = thrust required (kN)")
    f.update_layout(title_text="Thrust required: parasite + induced drag")
    figs["drag"] = T.style_fig(_level_base(f, df, cs, inp, lf), 340)

    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=df["Power required (MW)"], name="Power required", line=dict(color=C["cyan"], width=3),
                           hovertemplate="%{y:.2f} MW"))
    f.add_trace(go.Scatter(x=[cs.best_power], y=[cs.power_min_w / 1e6], mode="markers", name="Minimum power",
                           marker=dict(color=C["violet"], size=12, symbol="diamond")))
    if ok:
        f.add_trace(go.Scatter(x=[inp.airspeed], y=[lf.power_w / 1e6], mode="markers", name="You",
                               marker=_marker(C["cyan"]), hoverinfo="skip"))
    f.update_yaxes(title_text="Power required (MW)")
    f.update_layout(title_text="Power required (drag \u00d7 speed)")
    figs["power"] = T.style_fig(_level_base(f, df, cs, inp, lf), 340)

    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=df["L/D"], name="L/D", line=dict(color=C["cyan"], width=3), hovertemplate="%{y:.2f}"))
    f.add_trace(go.Scatter(x=[cs.best_ld], y=[cs.ld_max], mode="markers", name="Best L/D",
                           marker=dict(color=C["green"], size=12, symbol="diamond")))
    if ok:
        f.add_trace(go.Scatter(x=[inp.airspeed], y=[lf.l_over_d], mode="markers", name="You",
                               marker=_marker(C["cyan"]), hoverinfo="skip"))
    f.update_yaxes(title_text="Lift-to-drag ratio")
    f.update_layout(title_text="Aerodynamic efficiency in level flight")
    figs["ld"] = T.style_fig(_level_base(f, df, cs, inp, lf), 340)
    return figs


def render_level(inp: Inputs):
    ac = inp.ac
    lf = level_flight(ac, inp.mass, inp.airspeed, inp.altitude, inp.wing_area, inp.bank)
    cs = characteristic_speeds(ac, inp.mass, inp.altitude, inp.wing_area, inp.bank)
    df = level_flight_sweep(ac, inp.mass, inp.altitude, inp.wing_area, inp.bank)
    T.hero("Steady level flight", "Level Flight Calculator",
           "Lift equals weight. What angle of attack, thrust and power does that take?",
           chips=[("Aircraft", ac.short), ("Mass", f"{inp.mass:,.0f} kg"), ("Speed", f"{inp.airspeed:.0f} m/s"),
                  ("Altitude", f"{inp.altitude:,.0f} m"), ("Bank", f"{inp.bank:.0f}\u00b0"),
                  ("Load factor", f"{lf.load_factor:.2f} g")])

    if not cs.envelope_exists:
        T.callout("bad", f"<b>No flyable speed range.</b> At this altitude and load, the stall speed "
                         f"({cs.stall:.0f} m/s) is above the Mach 0.8 model limit ({cs.mach_limit:.0f} m/s). "
                         "Try a lower altitude, lower mass or a smaller bank angle.")
    if not lf.attainable:
        st.markdown(T.badge("bad", "CANNOT SUSTAIN LEVEL FLIGHT") + "&nbsp; Below stall speed: the wing would need "
                    f"CL {lf.cl_required:.2f}, but CLmax is {cl_max(ac):.2f}.", unsafe_allow_html=True)
    elif not lf.within_mach_limit:
        st.markdown(T.badge("warn", "BEYOND MODEL LIMIT") + f"&nbsp; Mach {lf.mach:.2f}: compressibility is not modeled.",
                    unsafe_allow_html=True)
    else:
        st.markdown(T.badge("ok", "TRIMMED") + f"&nbsp; Level flight is possible here, "
                    f"{(lf.stall_margin - 1) * 100:.0f}% above stall speed.", unsafe_allow_html=True)

    T.section("What the wing must do", "at your selected airspeed")
    cl_tone = "ok" if lf.attainable else "bad"
    T.kpi_row([
        T.kpi("Required CL", f"{lf.cl_required:.3f}", "", f"CLmax {cl_max(ac):.2f}", cl_tone),
        T.kpi("Required angle of attack", f"{lf.alpha_required_deg:.2f}", "\u00b0", f"stall at {ac.alpha_stall_deg:.0f}\u00b0 (illustrative)", cl_tone),
        T.kpi("Thrust required", _fmt(lf.drag_n / 1000), "kN", "equals drag in steady flight", "warn"),
        T.kpi("Power required", _fmt(lf.power_w / 1e6, 2), "MW", "drag \u00d7 speed", "violet"),
    ])
    turn_rate = f"{lf.turn_rate_deg_s:.1f}" if inp.bank > 0 else "\u2014"
    turn_rad = f"{lf.turn_radius_m:,.0f}" if inp.bank > 0 else "\u2014"
    T.kpi_row([
        T.kpi("Lift-to-drag", f"{lf.l_over_d:.2f}", "", f"best {cs.ld_max:.1f} at {cs.best_ld:.0f} m/s", "ok"),
        T.kpi("Wing loading", _fmt(lf.wing_loading_kg_m2, 0), "kg/m\u00b2", f"{lf.weight_n / 1000:,.0f} kN weight"),
        T.kpi("Stall speed", f"{lf.stall_speed:.0f}", "m/s", f"at {lf.load_factor:.2f} g"),
        T.kpi("Speed margin", f"{lf.stall_margin:.2f}", "\u00d7 Vstall", "1.0 = stall", cl_tone),
    ])
    T.kpi_row([
        T.kpi("Load factor", f"{lf.load_factor:.2f}", "g", "1 / cos(bank)", "accent"),
        T.kpi("Max load factor here", f"{lf.max_load_factor:.1f}", "g", "aerodynamic limit only"),
        T.kpi("Turn rate", turn_rate, "\u00b0/s" if inp.bank > 0 else "", "level turn at this bank"),
        T.kpi("Turn radius", turn_rad, "m" if inp.bank > 0 else "", "level turn at this bank"),
    ])

    T.section("Key speeds", "stall, efficiency and the model limit")
    _speed_ruler(60, 350, cs, inp.airspeed)

    def row_for(v):
        s = level_flight(ac, inp.mass, v, inp.altitude, inp.wing_area, inp.bank)
        return [f"{v:.0f}<span class='u'>m/s</span>", f"{s.mach:.2f}",
                f"{s.drag_n / 1000:.1f}<span class='u'>kN</span>", f"{s.power_w / 1e6:.2f}<span class='u'>MW</span>"]

    T.table(["Speed", "Mach", "Drag", "Power"], [
        ("Stall speed (CLmax)", row_for(cs.stall * 1.000001), None),
        ("Best endurance (minimum power)", row_for(cs.best_power), None),
        ("Best range / glide (minimum drag)", row_for(cs.best_ld), None),
        ("Model Mach limit (0.8)", row_for(cs.mach_limit), None),
    ])

    if cs.envelope_exists:
        T.section("Level-flight envelope", "red = below stall speed, amber = beyond Mach 0.8, dotted line = you")
        figs = _level_figs(df, cs, inp, lf)
        c1, c2 = st.columns(2)
        with c1:
            T.show_fig(figs["alpha"])
            T.show_fig(figs["power"])
        with c2:
            T.show_fig(figs["drag"])
            T.show_fig(figs["ld"])

    with st.expander("Worked example with your numbers"):
        st.markdown(f"""
**Inputs:** {ac.name}, mass {inp.mass:,.0f} kg, wing area {inp.wing_area:.1f} m\u00b2, {inp.airspeed:.0f} m/s at {inp.altitude:,.0f} m, bank {inp.bank:.0f}\u00b0.

1. Weight: W = m g = {inp.mass:,.0f} \u00d7 {G0:.2f} = **{lf.weight_n:,.0f} N**
2. Load factor: n = 1 / cos({inp.bank:.0f}\u00b0) = **{lf.load_factor:.3f}**
3. Lift needed: L = n W = **{lf.lift_required_n:,.0f} N**
4. Dynamic pressure: q = **{lf.dynamic_pressure_pa:,.0f} Pa**
5. Required lift coefficient: CL = L / (q S) = **{lf.cl_required:.3f}**
6. Required angle of attack: \u03b1 = (CL \u2212 CL0) / CL\u03b1 = ({lf.cl_required:.3f} \u2212 {ac.cl0}) / {ac.cl_alpha_per_deg} = **{lf.alpha_required_deg:.2f}\u00b0**
7. Drag (= thrust required): D = q S (CD0 + k CL\u00b2) = **{lf.drag_n:,.0f} N**
8. Power required: P = D V = **{lf.power_w / 1e6:.2f} MW**
""")


# =====================================================================
#  AIRFLOW 3D
# =====================================================================
def render_airflow(inp: Inputs):
    if "k_flow" not in st.session_state:
        st.session_state["k_flow"] = "Aircraft model"
    source = st.radio("Show", ["Aircraft model", "My design", "Missiles"], horizontal=True, key="k_flow")
    if source == "Missiles":
        T.hero("3D visualization", "Airflow Around Missiles",
               "Drag a missile onto the 3D view. This view has its own angle-of-attack slider.")
        show_missile_viewer()
        return
    if source == "My design":
        T.hero("3D visualization", "Airflow Around Your Design",
               "Upload a model or send one from CAD. The sidebar sets the angle of attack and speed.")
        render_custom_flow(inp)
        return
    ac = inp.ac
    res = compute_flight_state(ac, inp.airspeed, inp.altitude, inp.alpha, inp.wing_area)
    T.hero("3D visualization", "Airflow & Wingtip Vortices",
           "Streamlines, tracers and tip vortices driven by your lift coefficient.",
           chips=[("Aircraft", ac.short), ("Speed", f"{inp.airspeed:.0f} m/s"), ("AoA", f"{inp.alpha:.1f}\u00b0"),
                  ("CL", f"{res.cl:.3f}"), ("L/D", f"{res.l_over_d:.1f}")])
    if res.is_stalled:
        T.callout("warn", "<b>Beyond the illustrative stall angle.</b> Real flow would separate from the wing here. "
                          "This visualization does not show separation.")

    params = {
        "name": ac.name, "V": int(round(inp.airspeed)), "alpha": float(inp.alpha), "cl": float(res.cl),
        "ld": float(res.l_over_d), "mach": float(res.mach),
        "lift_kn": float(res.lift_n / 1000), "drag_kn": float(res.drag_n / 1000),
    }
    html = build_airflow_html(params, VIEWER_HEIGHT)
    T.show_html(html, VIEWER_HEIGHT)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.caption("Use the panel inside the viewer to switch camera views, toggle layers, emphasize the vortices "
                   "or change the flow speed. Changing a sidebar slider rebuilds the scene.")
    with c2:
        st.download_button("Open full-screen (download viewer)", data=html, file_name="aerolab_airflow.html",
                           mime="text/html")

    T.section("How to read the picture")
    st.markdown("""
- **Streamlines** show where the air goes. They bend up ahead of the wing and down behind it. That is the **circulation** that produces lift.
- **Color** shows local air speed against the free stream. Yellow is faster, indigo is slower. Faster air over the top of the wing means lower pressure there (Bernoulli).
- **Wing shading** shows the same idea on the surface: blue is suction on top, red is higher pressure underneath.
- **Wingtip vortices** (pink) form because high-pressure air under the wing curls around the tip toward the low pressure above. The stronger the lift, the stronger the vortex. They are the source of induced drag.
- **Dashed lines** mark the relative wind (blue) and the aircraft centerline (orange). The angle between them is the angle of attack.
- **Arrows** show lift (yellow) and drag (orange), drawn in the ratio L/D.
""")
    with st.expander("The physics behind it"):
        st.markdown("The lift circulation drawn in the scene comes from your lift coefficient through the "
                    "Kutta\u2013Joukowski theorem:")
        st.latex(r"L = \rho\,V\,\Gamma\,b' \quad\Longrightarrow\quad \Gamma = \frac{C_L\,V\,S}{2\,b'}")
        st.markdown("A swept horseshoe vortex of strength \u0393 is placed along the wing. By the Biot\u2013Savart law its "
                    "bound part makes upwash ahead of the wing and downwash behind it, and its trailing legs are the wingtip vortices.")
        st.latex(r"\vec{v} = \frac{\Gamma}{4\pi}\,\frac{\vec{r}_1\times\vec{r}_2}{|\vec{r}_1\times\vec{r}_2|^2}\;\vec{r}_0\cdot\left(\frac{\vec{r}_1}{|\vec{r}_1|}-\frac{\vec{r}_2}{|\vec{r}_2|}\right)")
    T.callout("info", "<b>Illustrative, not CFD.</b> The flow combines a uniform stream, flow around the body, a lift vortex "
                      "and a surface model that makes air slide around the aircraft. Real fighter flow also has boundary layers, "
                      "shock waves, vortex breakdown and separation. Each 3D shape is a simplified approximation "
                      "of the selected aircraft.")


# =====================================================================
#  COMPARE
# =====================================================================
def render_compare(inp: Inputs):
    T.hero("Side by side", "Aircraft Comparison",
           "Same flight condition, each aircraft with its own wing area and mass.",
           chips=[("Speed", f"{inp.airspeed:.0f} m/s"), ("Altitude", f"{inp.altitude:,.0f} m"),
                  ("AoA", f"{inp.alpha:.1f}\u00b0"), ("Bank", f"{inp.bank:.0f}\u00b0")])
    names = list(AIRCRAFT)
    default = [inp.ac.name] + [n for n in names if n != inp.ac.name][:1]
    picks = st.multiselect("Aircraft to compare (2 to 3)", names, default=default, max_selections=3)
    if len(picks) < 2:
        T.callout("info", "Pick at least two aircraft to compare.")
        return

    with st.expander("Reference masses (illustrative, editable)"):
        cols = st.columns(len(picks))
        masses = {}
        for col, n in zip(cols, picks):
            masses[n] = col.number_input(f"{AIRCRAFT[n].short} mass (kg)", 3000, 60000,
                                         int(AIRCRAFT[n].ref_mass_kg), 500, key=f"cmp_mass_{n}")

    data = []
    for i, n in enumerate(picks):
        ac = AIRCRAFT[n]
        s_area, m = ac.wing_area_m2, float(masses[n])
        res = compute_flight_state(ac, inp.airspeed, inp.altitude, inp.alpha, s_area)
        lf = level_flight(ac, m, inp.airspeed, inp.altitude, s_area, inp.bank)
        cs = characteristic_speeds(ac, m, inp.altitude, s_area, inp.bank)
        data.append(dict(ac=ac, S=s_area, m=m, res=res, lf=lf, cs=cs, color=SERIES[i]))

    def best(vals, mode):
        if mode == "high":
            return int(np.argmax(vals))
        if mode == "low":
            return int(np.argmin(vals))
        return None

    def row(label, vals, fmt, mode=None, unit=""):
        cells = [(fmt.format(v) + (f"<span class='u'>{unit}</span>" if unit else "")) for v in vals]
        return (label, cells, best(vals, mode))

    ld_max_vals = [best_glide(d["ac"])[1] for d in data]
    stall_vals = [d["cs"].stall for d in data]
    loading_vals = [d["m"] / d["S"] for d in data]
    T.section("Highlights")
    T.kpi_row([
        T.kpi("Highest (L/D)max", data[int(np.argmax(ld_max_vals))]["ac"].short, "", f"{max(ld_max_vals):.1f} (model)", "ok"),
        T.kpi("Lowest stall speed", data[int(np.argmin(stall_vals))]["ac"].short, "", f"{min(stall_vals):.0f} m/s at 1 g", "accent"),
        T.kpi("Lowest wing loading", data[int(np.argmin(loading_vals))]["ac"].short, "", f"{min(loading_vals):.0f} kg/m\u00b2", "violet"),
    ])

    T.section("Comparison table", "teal = best in row. Coefficients are illustrative, so rankings are teaching examples only")
    alpha_cells = [d["lf"].alpha_required_deg if d["lf"].attainable else float("nan") for d in data]
    alpha_row_cells = [("\u2014" if np.isnan(v) else f"{v:.1f}<span class='u'>\u00b0</span>") for v in alpha_cells]
    T.table([d["ac"].short for d in data], [
        row("Wing area (public reference)", [d["S"] for d in data], "{:.1f}", None, "m\u00b2"),
        row("Reference mass (illustrative)", [d["m"] for d in data], "{:,.0f}", None, "kg"),
        row("Wing loading", loading_vals, "{:.0f}", None, "kg/m\u00b2"),
        row("Lift at your AoA", [d["res"].lift_n / 1000 for d in data], "{:.1f}", None, "kN"),
        row("Drag at your AoA", [d["res"].drag_n / 1000 for d in data], "{:.1f}", None, "kN"),
        row("L/D at your AoA", [d["res"].l_over_d for d in data], "{:.2f}", "high"),
        row("(L/D)max", ld_max_vals, "{:.2f}", "high"),
        row("CLmax", [cl_max(d["ac"]) for d in data], "{:.2f}", "high"),
        row("Stall speed (level, 1 load factor)", stall_vals, "{:.0f}", "low", "m/s"),
        row("Best L/D speed", [d["cs"].best_ld for d in data], "{:.0f}", None, "m/s"),
        ("AoA for level flight at your speed", alpha_row_cells, None),
    ])

    T.section("Charts")
    t1, t2, t3, t4 = st.tabs(["Lift & drag", "Drag polar", "Efficiency", "Level flight"])
    with t1:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Lift", "Drag"), horizontal_spacing=0.09)
        for d in data:
            df = sweep_airspeed(d["ac"], inp.altitude, inp.alpha, d["S"])
            x = df["Airspeed (m/s)"]
            fig.add_trace(go.Scatter(x=x, y=df["Lift (N)"] / 1000, name=d["ac"].short, legendgroup=d["ac"].short,
                                     line=dict(color=d["color"], width=3), hovertemplate="%{y:,.1f} kN"), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=df["Drag (N)"] / 1000, name=d["ac"].short, legendgroup=d["ac"].short,
                                     showlegend=False, line=dict(color=d["color"], width=3), hovertemplate="%{y:,.1f} kN"), 1, 2)
        fig.update_annotations(font=dict(size=12, color="#cfe0ff"))
        fig.update_xaxes(title_text="Airspeed (m/s)")
        fig.update_yaxes(title_text="Lift (kN)", row=1, col=1)
        fig.update_yaxes(title_text="Drag (kN)", row=1, col=2)
        T.show_fig(T.style_fig(fig, 400))
    with t2:
        fig = go.Figure()
        for d in data:
            ac = d["ac"]
            a = np.linspace(-5, ac.alpha_stall_deg, 100)
            cl = lift_coefficient(a, ac)
            fig.add_trace(go.Scatter(x=drag_coefficient(cl, ac), y=cl, name=ac.short, line=dict(color=d["color"], width=3),
                                     hovertemplate="CD %{x:.4f}  CL %{y:.3f}<extra></extra>"))
            cl_star, _ = best_glide(ac)
            fig.add_trace(go.Scatter(x=[2 * ac.cd0], y=[cl_star], mode="markers", showlegend=False,
                                     marker=dict(color=d["color"], size=11, symbol="diamond"), hoverinfo="skip"))
        fig.update_xaxes(title_text="Drag coefficient CD", rangemode="tozero")
        fig.update_yaxes(title_text="Lift coefficient CL")
        fig.update_layout(hovermode="closest")
        T.show_fig(T.style_fig(fig, 420))
        st.caption("Diamonds mark each aircraft's best lift-to-drag point.")
    with t3:
        fig = go.Figure()
        for d in data:
            df = sweep_alpha(d["ac"], inp.airspeed, inp.altitude, d["S"])
            fig.add_trace(go.Scatter(x=df["Angle of attack (deg)"], y=df["L/D"], name=d["ac"].short,
                                     line=dict(color=d["color"], width=3), hovertemplate="%{y:.2f}"))
            fig.add_trace(go.Scatter(x=[inp.alpha], y=[d["res"].l_over_d], mode="markers", showlegend=False,
                                     marker=_marker(d["color"]), hoverinfo="skip"))
        fig.update_xaxes(title_text="Angle of attack (deg)")
        fig.update_yaxes(title_text="Lift-to-drag ratio")
        T.show_fig(T.style_fig(fig, 400))
    with t4:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Angle of attack needed", "Thrust required"),
                            horizontal_spacing=0.09)
        for d in data:
            df = level_flight_sweep(d["ac"], d["m"], inp.altitude, d["S"], inp.bank)
            x = df["Airspeed (m/s)"]
            fig.add_trace(go.Scatter(x=x, y=df["AoA required (deg)"], name=d["ac"].short, legendgroup=d["ac"].short,
                                     line=dict(color=d["color"], width=3), hovertemplate="%{y:.2f}\u00b0"), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=df["Total drag (kN)"], name=d["ac"].short, legendgroup=d["ac"].short,
                                     showlegend=False, line=dict(color=d["color"], width=3), hovertemplate="%{y:.2f} kN"), 1, 2)
        fig.update_annotations(font=dict(size=12, color="#cfe0ff"))
        fig.update_xaxes(title_text="Airspeed (m/s)")
        fig.update_yaxes(title_text="AoA (deg)", row=1, col=1)
        fig.update_yaxes(title_text="Drag (kN)", row=1, col=2)
        T.show_fig(T.style_fig(fig, 400))
        st.caption("Each curve starts at that aircraft's stall speed for its own mass. Lines begin where level flight becomes possible.")


# =====================================================================
#  THEORY
# =====================================================================
def render_theory(inp: Inputs):
    T.hero("Reference", "Equations & Theory", "Every formula the app uses, with what it means.")
    t1, t2, t3, t4 = st.tabs(["Atmosphere", "Forces", "Level flight", "Wingtip vortices"])
    with t1:
        st.markdown("Air thins as you climb. Below 11 km the temperature falls linearly with altitude:")
        st.latex(r"T = T_0 - L\,h \qquad p = p_0\left(\frac{T}{T_0}\right)^{g/(L R)}")
        st.latex(r"\rho = \frac{p}{R\,T} \qquad a = \sqrt{\gamma R T} \qquad M = \frac{V}{a}")
        st.caption("Above 11 km the temperature is constant at 216.65 K and pressure decays exponentially.")
    with t2:
        st.latex(r"q = \tfrac{1}{2}\,\rho\,V^2")
        st.markdown("Dynamic pressure is the kinetic energy of the airflow per unit volume. Double the speed and it quadruples.")
        st.latex(r"L = q\,S\,C_L \qquad C_L = C_{L0} + C_{L\alpha}\,\alpha")
        st.latex(r"D = q\,S\,C_D \qquad C_D = C_{D0} + k\,C_L^{2}")
        st.markdown("Drag is **parasite drag** (friction and form, $C_{D0}$) plus **induced drag** (the price of making lift, $k\\,C_L^2$). "
                    "In real wings $k = 1/(\\pi\\,e\\,AR)$, so a longer, thinner wing pays less induced drag.")
        st.latex(r"\frac{L}{D} = \frac{C_L}{C_D} \qquad \left(\frac{L}{D}\right)_{max} = \frac{1}{2\sqrt{C_{D0}\,k}} \quad\text{at}\quad C_L^* = \sqrt{\frac{C_{D0}}{k}}")
    with t3:
        st.markdown("In steady level flight, lift balances weight and thrust balances drag. In a banked level turn, lift must also "
                    "turn the aircraft, so it must carry more than the weight:")
        st.latex(r"n = \frac{1}{\cos\phi} \qquad L = n\,W \qquad C_L = \frac{n\,W}{q\,S}")
        st.latex(r"\alpha = \frac{C_L - C_{L0}}{C_{L\alpha}} \qquad T = D \qquad P = D\,V")
        st.latex(r"V_{stall} = \sqrt{\frac{2\,n\,W}{\rho\,S\,C_{L,max}}}")
        st.markdown("Two speeds matter for efficiency. **Minimum drag** (best range) happens at $C_L^*$. "
                    "**Minimum power** (best endurance) happens at a higher lift coefficient, so at a lower speed:")
        st.latex(r"C_{L,mp} = \sqrt{\frac{3\,C_{D0}}{k}}")
        st.latex(r"\dot\psi = \frac{g\sqrt{n^2-1}}{V} \qquad R = \frac{V^2}{g\sqrt{n^2-1}}")
    with t4:
        st.markdown("A lifting wing has higher pressure below and lower pressure above. At the tips, air curls around from "
                    "bottom to top, forming a trailing vortex. The wing is modeled as a horseshoe vortex whose strength follows from lift:")
        st.latex(r"L = \rho\,V\,\Gamma\,b' \quad\Rightarrow\quad \Gamma = \frac{C_L\,V\,S}{2\,b'}")
        st.markdown("The two trailing vortices rotate in opposite directions. Between them the air moves **down** (downwash). "
                    "Outside the tips it moves **up** (upwash). Downwash behind the wing tilts the local lift vector backward, "
                    "which is the origin of induced drag.")
    st.caption("Open the Level Flight page for these equations evaluated with your own numbers.")


# =====================================================================
#  ABOUT
# =====================================================================
def render_about(inp: Inputs):
    T.hero("Documentation", "Assumptions & About", "What is real, what is illustrative, and where the model stops.")
    T.callout("info", "<b>AeroLab is an educational tool.</b> It does not replace wind-tunnel, CFD or flight-test data, "
                      "and none of its performance numbers are real fighter data.")
    T.section("What is real and what is illustrative")
    st.markdown("""
- **Real:** the International Standard Atmosphere equations and the standard aerodynamic relations.
- **Approximate public values:** wing areas.
- **Round, illustrative numbers:** reference masses (just starting values for the weight slider).
- **Illustrative teaching numbers:** CL0, CL\u03b1, stall angle, CD0 and k.
""")
    T.table(["Wing area (m\u00b2)", "Ref. mass (kg)", "CL0", "CL\u03b1 (/deg)", "Stall \u03b1 (\u00b0)", "CD0", "k"], [
        (a.short, [f"{a.wing_area_m2:.1f}", f"{a.ref_mass_kg:,.0f}", f"{a.cl0:.2f}", f"{a.cl_alpha_per_deg:.3f}",
                   f"{a.alpha_stall_deg:.0f}", f"{a.cd0:.3f}", f"{a.k:.2f}"], None)
        for a in AIRCRAFT.values()])
    st.caption("Only the wing area column is based on public figures. Everything else is illustrative.")
    T.section("Simplifications")
    st.markdown("""
- Steady flight, one reference wing area, thrust aligned with the flight path.
- Illustrative thrust that falls with air density and does not change with Mach.
- Illustrative structural g limits; no gust loads.
- Linear lift curve with a simple, invented post-stall drop. Parabolic drag polar.
- **No** compressibility, wave drag or Mach effects (the model is flagged above Mach 0.8).
- No flaps, control surfaces, thrust vectoring, sideslip or ground effect.
- The airflow view is qualitative: simplified potential flow plus a horseshoe vortex, on a simplified shape of each aircraft.
- **Airfoil 2D:** Hess-Smith panel method; Thwaites laminar layer; Michel transition; Head turbulent closure;
  Squire-Young drag; Karman-Tsien compressibility; empirical viscous lift and separation corrections. Not coupled, not CFD.
- **Airflow 3D, your own model:** 3D source panel method; incompressible, inviscid, no wake, so no lift or drag.
- **Fluids:** ideal gas and Sutherland viscosity; water from temperature correlations.
- **Inverse design:** CST shape fitted by least squares to a target inviscid pressure curve.
- **Two-circle fight and fuel:** level-turn equations with illustrative thrust, mass and fuel-consumption values.
- **Dogfight:** simplified cockpit visibility geometry; feature descriptions are general public knowledge.
- **Missiles:** stylised shapes and qualitative airflow only.
- **Shockwaves:** two-dimensional shock-expansion theory for sharp airfoils; Billig bow-shock correlation and
  modified Newtonian pressure for a blunt nose. Inviscid perfect gas; waves do not interact.
- **Wing 3D:** vortex lattice with Trefftz-plane induced drag and strip-theory profile drag. Incompressible.
- The Design Lab does not change the aircraft pages, which still use their illustrative coefficients.
""")
    T.section("Ideas for next versions")
    st.markdown("""
- Viscous-inviscid coupling for the airfoil solver
- Supersonic drag rise and Mach-dependent thrust
- Gust lines on the V-n diagram
- Exportable PDF reports
""")
    st.markdown('<div class="foot">AeroLab 8.0 \u00b7 Educational model \u00b7 Built with Python, Streamlit, NumPy, Pandas, Plotly and Three.js</div>',
                unsafe_allow_html=True)
