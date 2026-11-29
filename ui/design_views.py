"""AeroLab - Design Lab pages: CAD sketch, 2D airfoil analysis, 3D wing analysis."""
import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

from core.aero import isa_atmosphere
from core.airfoil import naca4, parse_dat, properties, repanel, to_dat
from core.analysis2d import analyse, flow_field, polar
from core.cad import COMPONENT_DIR
from core.fluids import FLUIDS, fluid_properties
from core.inverse import STATIONS, design, pressure_at_stations
from core.panel2d import PanelSolver
from core.vlm import VortexLattice, Wing, profile_drag
from ui import theme as T
from ui.theme import C

_cad_component = components.declare_component("aerolab_cad", path=str(COMPONENT_DIR))
_cp_component = components.declare_component("aerolab_cp", path=str(COMPONENT_DIR.with_name("cp_component")))
DEFAULT_SPEED = {"Air": 50.0, "Water": 5.0}

COLORS = [C["cyan"], C["amber"], C["violet"], C["green"], C["pink"], C["blue"]]


def _init(key, value):
    """Give a widget a starting value without overriding what the user chose."""
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def _line(x, y, name, color, dash=None, width=2.5, **kw):
    return go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=width, dash=dash), **kw)


def _show(fig, xtitle, ytitle, title="", height=340, legend=True):
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text=ytitle)
    fig.update_layout(title_text=title)
    T.style_fig(fig, height, legend)
    fig.update_layout(hovermode="closest")
    T.show_fig(fig)


# =====================================================================
#  CAD
# =====================================================================
def render_cad():
    T.hero("Design lab", "CAD: Sketch & Extrude",
           "Draw with splines or lines, generate any NACA 4-digit airfoil, extrude it and export.")
    error = st.session_state.pop("cad_error", None)
    if error:
        st.error(error)
    value = _cad_component(project=st.session_state.get("cad_initial"), key="cad_tool", default=None)
    if value:
        _receive(value)
    with st.expander("How to use it"):
        st.markdown("""
1. **Airfoil:** type four digits and a chord, then press **Generate airfoil**.
2. **Your own shape:** choose **Spline** or **Polyline**, click to place points, then press **Enter**.
   A dimension box opens after each segment: type a length or angle and press **Enter**, or just keep clicking.
   Closing a shape asks for its width and height. Click any yellow dimension to edit it later.
3. **Edit:** choose **Select** and drag a point. Drag empty space to pan, scroll to zoom.
4. **Extrude:** set the length. Tip scale, sweep and twist make a tapered wing. **Mirror** makes both halves.
5. **Analyse:** drag the sketch (or the chip above it) onto **Airfoil 2D analysis** or **Airflow 3D**. Clicking a target works too.
6. **Export:** **STL** for 3D printing or other CAD tools, **.dat** for airfoil coordinates.

Closed shapes are kept when you switch pages, until you reload the browser tab. Use **Save project** to keep a copy.
""")


def _receive(value):
    """Store what the CAD component reported and open the requested page."""
    st.session_state["cad_project"] = value.get("project")
    send = value.get("send")
    if not send or st.session_state.get("cad_handled") == send.get("id"):
        return
    st.session_state["cad_handled"] = send["id"]
    name = str(send.get("name", "CAD sketch"))[:60]
    try:
        if send["dest"] == "airfoil":
            _, pts = parse_dat(send["dat"])
            pts = repanel(pts)
            if properties(pts)["min_thickness"] <= 0:
                raise ValueError("The upper and lower surfaces cross or touch.")
            st.session_state["airfoil_cad"] = (name, pts)
            st.session_state["pending"] = {"k_section": "Design Lab", "k_page_d": "Airfoil 2D",
                                           "k_src": "From CAD"}
        else:
            st.session_state["design_mesh"] = (name + ".stl", send["stl"].encode("ascii", errors="replace"))
            st.session_state["pending"] = {"k_section": "Aircraft", "k_page_a": "Airflow 3D",
                                           "k_flow": "My design", "k_fwd": "-X", "k_up": "+Y"}
    except (ValueError, KeyError, np.linalg.LinAlgError) as err:
        st.session_state["cad_error"] = f"That sketch cannot be analysed as an airfoil: {err}"
    st.rerun()


# =====================================================================
#  2D AIRFOIL
# =====================================================================
@st.cache_data(show_spinner=False, max_entries=60)
def _polar(pts, a_min, a_max, step, re, mach, trip_u, trip_l):
    return polar(pts, np.arange(a_min, a_max + step / 2, step), re, mach, trip_u, trip_l)


@st.cache_data(show_spinner=False, max_entries=20)
def _field(pts, alpha):
    return flow_field(pts, alpha)


def _pick_airfoil():
    source = st.radio("Airfoil source", ["NACA 4-digit", "Upload .dat", "From CAD", "Inverse design"], horizontal=True,
                      key=_init("k_src", "NACA 4-digit"))
    if source == "Inverse design":
        if "airfoil_designed" in st.session_state:
            return st.session_state["airfoil_designed"]
        st.info("Create one on the Inverse design tab, then choose Use this airfoil.")
        return None, None
    if source == "From CAD":
        if "airfoil_cad" in st.session_state:
            return st.session_state["airfoil_cad"]
        st.info("Open CAD Sketch and drag your sketch onto Airfoil 2D analysis.")
        return None, None
    if source == "NACA 4-digit":
        code = st.text_input("Four digits", max_chars=4, key=_init("k_naca", "2412"))
        try:
            return f"NACA {code}", repanel(naca4(code))
        except ValueError as err:
            st.error(str(err))
            return None, None
    upload = st.file_uploader("Selig or Lednicer .dat file", type=["dat", "txt"])
    if upload is not None:
        try:
            text = upload.getvalue().decode("utf-8", errors="replace")
            if len(text.splitlines()) > 1500:
                raise ValueError("That file has too many points (limit 1500 lines).")
            name, pts = parse_dat(text)
            pts = repanel(pts)
            if properties(pts)["min_thickness"] <= 0:
                raise ValueError("The upper and lower surfaces cross or touch. Check the outline.")
            st.session_state["airfoil_upload"] = (name, pts)
        except (ValueError, np.linalg.LinAlgError) as err:
            st.error(f"Could not use that file: {err}")
            return None, None
    if "airfoil_upload" in st.session_state:
        return st.session_state["airfoil_upload"]
    st.info("Upload a Selig or Lednicer coordinate file.")
    return None, None


def _cp_figure(res, pts):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04)
    i = int(np.argmin(res["mid"][:, 0]))
    inv = res["inviscid"]["cp"]
    for part, name, color in ((slice(i, None), "Upper", C["cyan"]), (slice(0, i + 1), "Lower", C["amber"])):
        fig.add_trace(_line(res["mid"][part, 0], res["cp"][part], name, color), 1, 1)
    fig.add_trace(go.Scatter(x=res["mid"][:, 0], y=inv, name="Incompressible", mode="lines",
                             line=dict(color=C["muted"], width=1, dash="dot")), 1, 1)
    if np.isfinite(res["cp_crit"]) and res["cp_crit"] > res["cp"].min() - 2:
        fig.add_hline(y=res["cp_crit"], line_dash="dash", line_color=C["red"], row=1, col=1)
    fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], fill="toself", showlegend=False,
                             line=dict(color=C["cyan"], width=1.5), hoverinfo="skip"), 2, 1)
    for x, name, color, where in ((res["x_tr_upper"], "transition (top)", C["green"], "top right"),
                                  (res["x_sep"], "separation", C["red"], "bottom left")):
        if x < 0.97:
            fig.add_vline(x=x, line_dash="dot", line_color=color, row=1, col=1,
                          annotation_text=name, annotation_font_color=color,
                          annotation_position=where)
    fig.update_yaxes(title_text="Cp (negative up)", autorange="reversed", row=1, col=1)
    fig.update_yaxes(range=[-0.2, 0.2], title_text="y / c", row=2, col=1)
    fig.update_xaxes(title_text="x / c", row=2, col=1)
    T.style_fig(fig, 520)
    fig.update_layout(hovermode="closest")
    return fig


def _flow_figure(pts, alpha):
    x, y, speed, path, body = _field(pts, alpha)
    fig = go.Figure(go.Heatmap(x=x, y=y, z=speed, colorscale="Turbo", zmin=0, zmax=1.8,
                               colorbar=dict(title=dict(text="V / V\u221e"))))
    for k in range(path.shape[1]):
        fig.add_trace(go.Scatter(x=path[:, k, 0], y=path[:, k, 1], mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(255,255,255,0.65)", width=1)))
    fig.add_trace(go.Scatter(x=body[:, 0], y=body[:, 1], fill="toself", fillcolor="#0d1424", mode="lines",
                             line=dict(color="#ffffff", width=2), hoverinfo="skip"))
    # reference lines through the trailing edge: wind direction and chord line
    a = np.radians(alpha)
    te = np.array([0.25 + 0.75 * np.cos(a), -0.75 * np.sin(a)])
    chord_end = te + 0.45 * np.array([np.cos(a), -np.sin(a)])
    le = te - 1.12 * np.array([np.cos(a), -np.sin(a)])
    fig.add_trace(go.Scatter(x=[le[0], chord_end[0]], y=[le[1], chord_end[1]], mode="lines", hoverinfo="skip",
                             line=dict(color="#fb923c", width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=[te[0], te[0] + 0.45], y=[te[1], te[1]], mode="lines", hoverinfo="skip",
                             line=dict(color="#ffffff", width=2, dash="dot")))
    arc = np.linspace(0, -a, 30)
    fig.add_trace(go.Scatter(x=te[0] + 0.36 * np.cos(arc), y=te[1] + 0.36 * np.sin(arc), mode="lines",
                             hoverinfo="skip", line=dict(color="#fbbf24", width=3)))
    fig.add_annotation(x=0.02, y=0.97, xref="x domain", yref="y domain", showarrow=False, xanchor="left",
                       text=f"<b>Angle of attack \u03b1 = {alpha:+.1f}\u00b0</b>", font=dict(size=18, color="#ffffff"),
                       bgcolor="rgba(7,11,20,0.85)", borderpad=6)
    fig.add_annotation(x=-0.28, y=-0.5, ax=-0.55, ay=-0.5, axref="x", ayref="y", text="", arrowhead=2,
                       arrowwidth=3, arrowcolor="#ffffff")
    fig.add_annotation(x=-0.42, y=-0.45, text="WIND", showarrow=False, font=dict(color="#ffffff"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, range=[-0.6, 0.6], title_text="y / c")
    fig.update_xaxes(range=[-0.6, 1.5], title_text="x / c", constrain="domain")
    T.style_fig(fig, 540, legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def _single_point(name, pts, re, mach, trips, gamma):
    alpha = st.slider("Angle of attack (deg)", -10.0, 22.0, step=0.5, key=_init("k_a2d", 4.0))
    res = analyse(PanelSolver(pts), alpha, re, mach, *trips, gamma=gamma)
    for message in res["warnings"]:
        T.callout("warn", T.esc(message))
    T.kpi_row([
        T.kpi("Lift coefficient", f"{res['cl']:.3f}", "", f"inviscid {res['cl_inviscid']:.3f}", "accent"),
        T.kpi("Drag coefficient", f"{res['cd']:.5f}", "", f"{res['cd'] * 1e4:.0f} drag counts", "warn"),
        T.kpi("Moment (c/4)", f"{res['cm']:.4f}", "", "nose-up positive", "violet"),
        T.kpi("L / D", f"{res['l_over_d']:.1f}", "", "", "ok"),
    ])
    T.kpi_row([
        T.kpi("Transition, top", f"{res['x_tr_upper']:.2f}", "x/c", res["upper"]["transition"]),
        T.kpi("Transition, bottom", f"{res['x_tr_lower']:.2f}", "x/c", res["lower"]["transition"]),
        T.kpi("Separation", "none" if res["x_sep"] >= 0.97 else f"{res['x_sep']:.2f}",
              "" if res["x_sep"] >= 0.97 else "x/c", "suction side"),
    ])
    t1, t2, t3 = st.tabs(["Pressure", "Flow field", "Boundary layer"])
    with t1:
        T.show_fig(_cp_figure(res, pts))
    with t2:
        T.show_fig(_flow_figure(pts, alpha))
        st.caption("The wind always comes from the left, so the airfoil tilts with the angle of attack. "
                   "Dashed orange: chord line. Inviscid, incompressible flow: no wake or separation is drawn.")
    with t3:
        for key, label in (("cf", "Skin friction Cf"), ("H", "Shape factor H"),
                           ("delta_star", "Displacement thickness δ*/c")):
            fig = go.Figure([_line(res[s]["x"], res[s][key], n, c) for s, n, c in
                             (("upper", "Upper", C["cyan"]), ("lower", "Lower", C["amber"]))])
            _show(fig, "x / c", label, height=270)


def _polar_tab(name, pts, re, mach, trips, fluid, speed, chord):
    c1, c2, c3 = st.columns([2, 2, 2])
    a_range = c1.slider("Angle range (deg)", -12.0, 22.0, step=1.0, key=_init("k_arange", (-10.0, 15.0)))
    extra = c2.text_input("Compare NACA codes (comma separated)", key=_init("k_cmp", "0012"))
    speed_text = c3.text_input("Compare other speeds (m/s, comma separated)", key=_init("k_vcmp", ""))
    cases = [(f"{name}, {speed:g} m/s", pts, re, mach)]
    try:
        for value in [v for v in speed_text.replace(" ", "").split(",") if v][:3]:
            v = float(value)
            r, m = fluid.reynolds(v, chord), fluid.mach(v)
            if not (v > 0 and 1e4 <= r <= 2e8 and m <= 0.7):
                raise ValueError(f"{value} m/s is outside the supported Reynolds or Mach range.")
            cases.append((f"{name}, {v:g} m/s", pts, r, m))
        for code in [v for v in extra.replace(" ", "").split(",") if v][:4]:
            cases.append((f"NACA {code}, {speed:g} m/s", repanel(naca4(code)), re, mach))
    except ValueError as err:
        st.error(f"Check the comparison inputs: {err}")
    results = [(label, _polar(p, a_range[0], a_range[1], 0.5, r, m, *trips)) for label, p, r, m in cases]

    plots = [("alpha", "cl", "α (deg)", "Cl", "Lift curve"), ("cd", "cl", "Cd", "Cl", "Drag polar"),
             ("alpha", "cm", "α (deg)", "Cm", "Pitching moment"),
             ("alpha", "l_over_d", "α (deg)", "L/D", "Efficiency"),
             ("alpha", "x_tr_upper", "α (deg)", "x/c", "Top-surface transition"),
             ("alpha", "x_sep", "α (deg)", "x/c", "Separation point")]
    columns = st.columns(2)
    for i, (xk, yk, xt, yt, title) in enumerate(plots):
        with columns[i % 2]:
            fig = go.Figure([_line(d[xk], d[yk], label, COLORS[j % len(COLORS)])
                             for j, (label, d) in enumerate(results)])
            _show(fig, xt, yt, title)
    rows = []
    for label, d in results:
        i = int(np.argmax(d["cl"]))
        at_end = " (end of range)" if i == len(d["cl"]) - 1 else ""
        rows.append((label, [f"{d['cl'][i]:.2f} at {d['alpha'][i]:.1f}°{at_end}",
                             f"{d['cd'].min():.5f}", f"{np.nanmax(d['l_over_d']):.1f}"], None))
    T.table(["Max Cl in range (estimate)", "Min Cd", "Max L/D"], rows)
    frame = pd.concat([pd.DataFrame(d).assign(case=label) for label, d in results])
    st.download_button("Download polars (CSV)", data=frame.to_csv(index=False),
                       file_name="aerolab_polars.csv", mime="text/csv")


def _flow_conditions():
    """Fluid, state, speed and chord. Reynolds and Mach numbers are calculated."""
    name = st.selectbox("Fluid", FLUIDS, key=_init("k_fluid", "Air"))
    manual = True
    if name == "Air":
        manual = st.toggle("Enter pressure and temperature myself", key=_init("k_manual", False))
    c1, c2, c3 = st.columns(3)
    if not manual:
        altitude = c1.number_input("Altitude (m)", 0, 20000, step=250, key=_init("k_alt2", 0),
                                   help="International Standard Atmosphere, 0 to 20 km")
        atm = isa_atmosphere(altitude)
        # filled in automatically from the standard atmosphere
        st.session_state["k_p_isa"] = atm.pressure_pa / 1000
        st.session_state["k_t_isa"] = atm.temperature_k - 273.15
        pressure = c2.number_input("Pressure (kPa)", format="%.3f", key="k_p_isa", disabled=True)
        temperature = c3.number_input("Temperature (\u00b0C)", format="%.2f", key="k_t_isa", disabled=True)
    else:
        pressure = c2.number_input("Pressure (kPa)", 0.1, 100000.0, step=5.0, format="%.3f",
                                   key=_init("k_p", 101.325))
        temperature = c3.number_input("Temperature (\u00b0C)", -120.0, 1200.0, step=1.0, format="%.2f",
                                      key=_init("k_t", 15.0))
        c1.caption("Density and viscosity follow from pressure and temperature.")
    c1, c2 = st.columns(2)
    speed = c1.number_input("Speed (m/s)", 0.01, 400.0, step=1.0, key=_init(f"k_v_{name}", DEFAULT_SPEED.get(name, 50.0)))
    chord = c2.number_input("Chord length (m)", 0.001, 50.0, step=0.1, format="%.3f", key=_init("k_chord", 1.0))
    try:
        fluid = fluid_properties(name, pressure * 1000, temperature + 273.15)
    except ValueError as err:
        st.error(str(err))
        return None
    return fluid, speed, chord


def _auto_charts(pts, re, mach, trips):
    T.section("Cl, Cd and Cm vs angle of attack", "\u221210\u00b0 to +15\u00b0, updates automatically")
    data = _polar(pts, -10.0, 15.0, 0.5, re, mach, *trips)
    for column, (key, label, title, color) in zip(st.columns(3), (
            ("cl", "Cl", "Lift coefficient", C["cyan"]), ("cd", "Cd", "Drag coefficient", C["amber"]),
            ("cm", "Cm (c/4)", "Moment coefficient", C["violet"]))):
        with column:
            _show(go.Figure(_line(data["alpha"], data[key], label, color)), "\u03b1 (deg)", label, title, 300, False)
    if np.any(data["x_sep"] < 0.85):
        st.caption("Some angles have large separated regions. Treat those parts of the curves as rough.")
    frame = pd.DataFrame(data)
    st.download_button("Download these curves (CSV)", data=frame.to_csv(index=False),
                       file_name="aerolab_cl_cd_cm.csv", mime="text/csv", key="auto_csv")


@st.cache_data(show_spinner="Solving for the new airfoil\u2026", max_entries=20)
def _design(pts, alpha, upper, lower):
    return design(pts, alpha, np.array(upper), np.array(lower))


def _inverse_tab(name, pts, re, mach, trips, gamma):
    st.markdown("Drag the pressure curve to what you **want**, then press the button. "
                "AeroLab searches for an airfoil shape that produces it.")
    alpha = st.slider("Design angle of attack (deg)", -4.0, 10.0, step=0.5, key=_init("k_a_inv", 3.0))
    upper, lower = pressure_at_stations(pts, alpha)
    token = hashlib.md5(np.round(pts, 6).tobytes() + str(alpha).encode()).hexdigest()[:12]
    value = _cp_component(base=dict(x=STATIONS.tolist(), upper=upper.tolist(), lower=lower.tolist()),
                          key=f"cp_{token}", default=None)
    st.caption("Pressures here are inviscid and incompressible. Higher on the chart means more suction.")
    if value:
        st.session_state["inverse_target"] = (token, value["upper"], value["lower"])
    saved = st.session_state.get("inverse_target")
    if not saved or saved[0] != token:
        return
    try:
        result = _design(pts, alpha, saved[1], saved[2])
    except (ValueError, np.linalg.LinAlgError) as err:
        st.error(f"No airfoil found: {err}")
        return
    new = repanel(result["points"])
    if result["rms"] > 0.04 or result["worst"] > 0.2:
        T.callout("warn", "<b>The target was not reached closely.</b> It may not be physically possible. "
                          "Try a smoother or smaller change.")
    else:
        T.callout("ok", "<b>Shape found.</b> Compare the achieved pressure with your target below.")
    before = analyse(PanelSolver(pts), alpha, re, mach, *trips, gamma=gamma)
    after = analyse(PanelSolver(new), alpha, re, mach, *trips, gamma=gamma)
    shape = properties(new)
    T.kpi_row([
        T.kpi("Cp match error", f"{result['rms']:.3f}", "", f"average (RMS), worst {result['worst']:.2f}", "accent"),
        T.kpi("Cl", f"{after['cl']:.3f}", "", f"was {before['cl']:.3f}", "ok"),
        T.kpi("Cd", f"{after['cd']:.5f}", "", f"was {before['cd']:.5f}", "warn"),
        T.kpi("Thickness", f"{shape['thickness'] * 100:.1f}", "%", f"camber {shape['camber'] * 100:.1f}%", "violet"),
    ])
    fig = go.Figure([_line(pts[:, 0], pts[:, 1], "Starting shape", C["muted"], "dash"),
                     _line(new[:, 0], new[:, 1], "New shape", C["cyan"])])
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    _show(fig, "x / c", "y / c", "Airfoil shape", 340)
    fig = go.Figure()
    for side, wanted, color in (("upper", saved[1], C["cyan"]), ("lower", saved[2], C["amber"])):
        fig.add_trace(_line(STATIONS, wanted, f"Target {side}", color, "dot"))
        fig.add_trace(_line(STATIONS, result[f"cp_{side}"], f"Achieved {side}", color))
    fig.update_yaxes(autorange="reversed")
    _show(fig, "x / c", "Cp (negative up)", "Pressure: target and achieved", 420)
    c1, c2 = st.columns(2)
    c1.download_button("Download new airfoil (.dat)", data=to_dat(f"Designed from {name}", new),
                       file_name="designed_airfoil.dat", mime="text/plain")
    if c2.button("Use this airfoil in the analysis"):
        st.session_state["airfoil_designed"] = (f"Designed from {name.replace('Designed from ', '')}", new)
        st.session_state["pending"] = {"k_src": "Inverse design"}
        st.rerun()


def render_airfoil():
    T.hero("Design lab", "2D Airfoil Analysis",
           "XFLR5-style analysis and inverse design: panel method, transition and a turbulent boundary layer.")
    left, right = st.columns([1, 1])
    with left:
        name, pts = _pick_airfoil()
        with st.expander("Forced transition"):
            trips = (st.slider("Top trip (x/c)", 0.02, 1.0, step=0.02, key=_init("k_tu", 1.0)),
                     st.slider("Bottom trip (x/c)", 0.02, 1.0, step=0.02, key=_init("k_tl", 1.0)))
    with right:
        conditions = _flow_conditions()
    if pts is None or conditions is None:
        return
    fluid, speed, chord = conditions
    re, mach = fluid.reynolds(speed, chord), fluid.mach(speed)
    T.kpi_row([
        T.kpi("Reynolds number", f"{re:,.0f}", "", "\u03c1 V c / \u03bc", "accent"),
        T.kpi("Mach number", f"{mach:.3f}", "", f"speed of sound {fluid.speed_of_sound:.0f} m/s", "ok"),
        T.kpi("Density", f"{fluid.density:.4g}", "kg/m\u00b3", fluid.name, "violet"),
        T.kpi("Viscosity", f"{fluid.viscosity:.3e}", "Pa\u00b7s", f"at {fluid.temperature_k - 273.15:.1f} \u00b0C", "warn"),
    ])
    if not 1e4 <= re <= 2e8 or mach > 0.7:
        st.error("This solver supports Reynolds numbers from 10,000 to 200 million and Mach up to 0.7. "
                 "Change the speed, chord or fluid state. For supersonic flow, open the Shockwaves page.")
        return
    if re < 5e4:
        T.callout("warn", "Very low Reynolds number: results are rough.")
    if fluid.vapour_pressure_pa:
        q = 0.5 * fluid.density * speed**2
        lowest = PanelSolver(pts).solve(15.0)["cp"].min(), PanelSolver(pts).solve(-10.0)["cp"].min()
        if fluid.pressure_pa + min(lowest) * q < fluid.vapour_pressure_pa:
            T.callout("warn", "<b>Cavitation possible</b> at some angles in this range. It is not modeled.")
    shape = properties(pts)
    if not 0.08 <= shape["thickness"] <= 0.16 or abs(shape["camber"]) > 0.025:
        T.callout("warn", "<b>Outside the best-checked shapes.</b> Maximum lift can be badly overestimated "
                          "for thin, thick or highly cambered sections.")
    _auto_charts(pts, re, mach, trips)
    t1, t2, t5, t3, t4 = st.tabs(["Single angle", "Compare polars", "Inverse design", "Geometry",
                                  "How accurate is it?"])
    with t1:
        _single_point(name, pts, re, mach, trips, fluid.gamma)
    with t2:
        _polar_tab(name, pts, re, mach, trips, fluid, speed, chord)
    with t5:
        _inverse_tab(name, pts, re, mach, trips, fluid.gamma)
    with t3:
        T.kpi_row([
            T.kpi("Max thickness", f"{shape['thickness'] * 100:.1f}", "% chord", f"at x/c {shape['thickness_x']:.2f}"),
            T.kpi("Max camber", f"{shape['camber'] * 100:.1f}", "% chord", f"at x/c {shape['camber_x']:.2f}"),
        ])
        fig = go.Figure(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="lines+markers", fill="toself",
                                   line=dict(color=C["cyan"]), marker=dict(size=3)))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        _show(fig, "x / c", "y / c", name, 340, False)
        st.download_button("Download coordinates (.dat)", data=to_dat(name, pts),
                           file_name="airfoil.dat", mime="text/plain")
    with t4:
        st.markdown("""
Spot checks against approximate published wind-tunnel values (Abbott & von Doenhoff, Re = 6 million):

| Section | Max Cl: tunnel | Max Cl: AeroLab |
|---|---|---|
| NACA 0012 (used for calibration) | about 1.55 | 1.51 |
| NACA 2412 | about 1.68 | 1.78 |
| NACA 0009 | about 1.32 | 1.41 |
| NACA 0006 | about 0.92 | 1.30 |
| NACA 4412 | about 1.65 | 2.10 |

**Trust more:** lift slope and drag at small angles on moderately thick sections.
**Trust less:** anything near or past stall, thin or highly cambered sections, low Reynolds numbers, and Mach above about 0.5.
The reference numbers are rounded from memory of published charts, so verify them before citing.
""")


# =====================================================================
#  3D WING
# =====================================================================
def _viscosity(temperature):
    return 1.716e-5 * (temperature / 273.15) ** 1.5 * (273.15 + 110.4) / (temperature + 110.4)


def _wing_geometry(wing, section):
    """3D wing built from the airfoil sections, plus dimensioned top and front views."""
    from core.wing_geometry import front_view, planform, surface
    X, Y, Z = surface(wing, section)
    fig = go.Figure(go.Surface(x=X, y=Y, z=Z, showscale=False, colorscale=[[0, "#2b7fb8"], [1, "#9fe3f5"]],
                               surfacecolor=Z, lighting=dict(ambient=0.55, diffuse=0.8, specular=0.25),
                               hovertemplate="x %{x:.2f} m, y %{y:.2f} m, z %{z:.2f} m<extra></extra>"))
    for k in range(0, X.shape[0], 6):                    # section outlines
        fig.add_trace(go.Scatter3d(x=X[k], y=Y[k], z=Z[k], mode="lines", hoverinfo="skip",
                                   line=dict(color="#0b2538", width=3)))
    hidden = dict(visible=False)
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#0a1222", showlegend=False,
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", bgcolor="#0a1222",
                                 camera=dict(eye=dict(x=-1.1, y=-1.1, z=0.75))))
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "responsive": True})
    st.caption(f"NACA {wing.airfoil} sections shown at true proportion, including twist and dihedral. Drag to rotate.")

    p = planform(wing)
    fig = go.Figure([
        go.Scatter(x=p["outline"][:, 0], y=p["outline"][:, 1], mode="lines", fill="toself", name="Wing",
                   line=dict(color=C["cyan"], width=2.5), fillcolor="rgba(34,211,238,0.18)"),
        _line(p["quarter"][:, 0], p["quarter"][:, 1], "Quarter-chord line", C["amber"], "dash", 1.8),
        _line(p["mac"][:, 0], p["mac"][:, 1], f"Mean chord {wing.mac:.2f} m", C["violet"], None, 4),
        _line([0, 0], [p["low"], p["high"]], "Centreline", C["muted"], "dot", 1),
    ])
    for x, y, text in p["labels"]:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(color="#ffffff", size=12),
                           bgcolor="rgba(7,11,20,0.8)")
    fig.update_xaxes(range=[-0.56 * wing.span, 0.56 * wing.span], constrain="domain")
    fig.update_yaxes(range=[p["high"], p["low"]], scaleanchor="x", scaleratio=1, constrain="domain")
    _show(fig, "span position y (m)", "distance aft x (m)", "Top view (nose is up)", 460)
    le = np.degrees(np.arctan(np.tan(np.radians(wing.sweep_deg)) - 0.5 * (wing.tip_chord - wing.root_chord) / wing.span))
    te = np.degrees(np.arctan(np.tan(np.radians(wing.sweep_deg)) + 1.5 * (wing.tip_chord - wing.root_chord) / wing.span))
    T.table(["Value"], [(label, [value], None) for label, value in (
        ("Leading-edge sweep", f"{le:.1f}\u00b0"), ("Quarter-chord sweep", f"{wing.sweep_deg:.1f}\u00b0"),
        ("Trailing-edge sweep", f"{te:.1f}\u00b0"), ("Taper ratio", f"{wing.tip_chord / wing.root_chord:.2f}"),
        ("Area", f"{wing.area:.2f} m\u00b2"), ("Aspect ratio", f"{wing.aspect_ratio:.2f}"))])

    f = front_view(wing)
    fig = go.Figure(_line(f[:, 0], f[:, 1], "Quarter-chord line", C["cyan"], None, 4))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    _show(fig, "y (m)", "height z (m)", "Front view (dihedral)", 240, False)
    c1, c2 = st.columns(2)
    for column, (label, chord, twist) in zip((c1, c2), (("Root", wing.root_chord, 0.0),
                                                        ("Tip", wing.tip_chord, wing.twist_deg))):
        a = np.radians(twist)
        d = (section - [0.25, 0]) * chord
        fig = go.Figure(_line(d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a),
                              -d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a), label, C["amber"]))
        half = 0.8 * max(wing.root_chord, wing.tip_chord)
        fig.update_xaxes(range=[-0.5 * half, 1.15 * half], constrain="domain")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        with column:
            _show(fig, "m", "m", f"{label} airfoil: chord {chord:.2f} m, incidence {twist:+.1f}\u00b0", 240, False)


def render_wing():
    T.hero("Design lab", "3D Wing Analysis",
           "Vortex lattice method with strip-theory profile drag, the approach XFLR5 uses.")
    c = st.columns(4)
    span = c[0].number_input("Span (m)", 0.2, 80.0, step=0.5, key=_init("k_span", 10.0))
    root = c[1].number_input("Root chord (m)", 0.05, 15.0, step=0.1, key=_init("k_root", 1.5))
    tip = c[2].number_input("Tip chord (m)", 0.02, 15.0, step=0.1, key=_init("k_tip", 0.9))
    code = c[3].text_input("NACA airfoil", max_chars=4, key=_init("k_wnaca", "2412"))
    c = st.columns(4)
    sweep_in = c[0].slider("Sweep angle (deg)", -30.0, 55.0, step=1.0, key=_init("k_sweep", 0.0))
    reference = c[0].radio("Sweep measured along", ["Quarter chord", "Leading edge"], horizontal=True,
                           key=_init("k_sweep_ref", "Quarter chord"))
    dihedral = c[1].slider("Dihedral (deg)", -10.0, 15.0, step=0.5, key=_init("k_dih", 3.0))
    twist = c[2].slider("Tip twist (deg)", -8.0, 4.0, step=0.5, key=_init("k_twist", -2.0))
    alpha = c[3].slider("Angle of attack (deg)", -6.0, 16.0, step=0.5, key=_init("k_wa", 4.0))
    c = st.columns(2)
    speed = c[0].slider("Airspeed (m/s)", 10, 150, step=5, key=_init("k_wv", 50))
    altitude = c[1].slider("Altitude (m)", 0, 12000, step=250, key=_init("k_wh", 0))

    sweep = sweep_in
    if reference == "Leading edge":                     # convert to the quarter-chord sweep the solver uses
        sweep = float(np.degrees(np.arctan(np.tan(np.radians(sweep_in)) + 0.5 * (tip - root) / span)))
    wing = Wing(span, root, tip, sweep, dihedral, twist, code)
    try:
        section = repanel(naca4(code))
        lattice = VortexLattice(wing)
    except ValueError as err:
        st.error(str(err))
        return
    atm = isa_atmosphere(altitude)
    per_metre = atm.density * speed / _viscosity(atm.temperature_k)
    mach = speed / atm.speed_of_sound
    reynolds = np.unique(np.clip(per_metre * np.array([tip, wing.mac, root]), 5e4, 1e8).round(-3))
    polars = {float(r): _polar(section, -10.0, 20.0, 1.0, float(r), 0.0, 1.0, 1.0) for r in reynolds}

    def total(a):
        s = lattice.solve(a)
        s["CDp"], s["stalled"] = profile_drag(wing, s, polars, per_metre)
        s["CD"] = s["CDi"] + s["CDp"]
        return s

    sol = total(alpha)
    if sol["stalled"] > 0:
        T.callout("warn", f"<b>{sol['stalled'] * 100:.0f}% of the wing is beyond the 2D section data.</b> "
                          "Expect local stall. These results are not reliable.")
    if mach > 0.3:
        T.callout("warn", f"<b>Mach {mach:.2f}.</b> This wing analysis ignores compressibility.")
    if wing.aspect_ratio < 4 or abs(sweep) > 35:
        T.callout("info", "Low aspect ratio or high sweep: leading-edge vortex flow is not modeled.")
    q = 0.5 * atm.density * speed**2
    T.kpi_row([
        T.kpi("Wing CL", f"{sol['CL']:.3f}", "", f"lift {q * wing.area * sol['CL']:,.0f} N", "accent"),
        T.kpi("Total CD", f"{sol['CD']:.4f}", "", f"drag {q * wing.area * sol['CD']:,.0f} N", "warn"),
        T.kpi("L / D", f"{sol['CL'] / sol['CD']:.1f}", "", "wing only", "ok"),
        T.kpi("Pitching moment", f"{sol['Cm']:.3f}", "", "about MAC quarter chord", "violet"),
    ])
    T.kpi_row([
        T.kpi("Induced CD", f"{sol['CDi']:.5f}", "", "Trefftz plane"),
        T.kpi("Profile CD", f"{sol['CDp']:.5f}", "", "from 2D polars"),
        T.kpi("Span efficiency e", f"{sol['e']:.3f}" if abs(sol["CL"]) > 0.05 else "—", "",
              "unreliable near zero lift"),
        T.kpi("Aspect ratio", f"{wing.aspect_ratio:.2f}", "", f"area {wing.area:.2f} m²"),
    ])
    t3, t1, t2 = st.tabs(["Wing geometry", "Spanwise loading", "Wing polars"])
    with t1:
        y, load = sol["y"], sol["cl_local"] * sol["chords"] / wing.mac
        ell = 4 * sol["CL"] * wing.area / (np.pi * span * wing.mac) * np.sqrt(np.maximum(1 - (2 * y / span)**2, 0))
        fig = go.Figure([_line(y, load, "Lift loading cl·c/MAC", C["cyan"]),
                         _line(y, ell, "Elliptical, same lift", C["muted"], "dash"),
                         _line(y, sol["cl_local"], "Local cl", C["amber"])])
        _show(fig, "Spanwise position y (m)", "Coefficient", height=420)
    with t2:
        alphas = np.arange(-6, 16.1, 1.0)
        runs = [total(a) for a in alphas]
        ok = np.array([r["stalled"] == 0 for r in runs])
        data = pd.DataFrame({k: [r[k] for r in runs] for k in ("alpha", "CL", "CD", "CDi", "CDp", "Cm")})
        shown = data.copy()
        shown.loc[~ok, ["CL", "CD", "CDi", "CDp", "Cm"]] = np.nan
        columns = st.columns(2)
        for i, (xk, yk, title) in enumerate((("alpha", "CL", "Lift"), ("CD", "CL", "Drag polar"),
                                             ("alpha", "Cm", "Moment"), ("alpha", "LD", "L/D"))):
            yy = shown["CL"] / shown["CD"] if yk == "LD" else shown[yk]
            with columns[i % 2]:
                _show(go.Figure(_line(shown[xk], yy, title, COLORS[i])), "α (deg)" if xk == "alpha" else xk,
                      "L/D" if yk == "LD" else yk, title, legend=False)
        st.caption("Points where any part of the wing is beyond the 2D data are hidden in the charts.")
        st.download_button("Download wing polar (CSV)", data=data.assign(within_2d_data=ok).to_csv(index=False),
                           file_name="aerolab_wing.csv", mime="text/csv")
    with t3:
        _wing_geometry(wing, section)
