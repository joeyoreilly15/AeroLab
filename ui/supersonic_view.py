"""AeroLab - Shockwaves page: supersonic airfoils and blunt-nose bow shocks."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.aero import isa_atmosphere
from core.supersonic import (SHAPES, Detached, bow_shock, flow_field, linear_theory, max_deflection,
                             polar, solve_airfoil, wave_lines)
from ui import theme as T
from ui.design_views import _init, _line, _show
from ui.theme import C

BLUNT = "Blunt nose"
VIEWS = {"Schlieren (shows the waves)": "schlieren", "Pressure": "p", "Mach number": "mach",
         "Temperature": "temperature"}
X_RANGE, Y_RANGE = (-0.6, 2.0), (-1.0, 1.0)


@st.cache_data(show_spinner=False, max_entries=60)
def _solve(shape, mach, alpha, thickness, position):
    result = solve_airfoil(shape, mach, alpha, thickness, position)
    return result, flow_field(result, nx=390, ny=300, x_range=X_RANGE, y_range=Y_RANGE), wave_lines(result)


@st.cache_data(show_spinner="Calculating curves…", max_entries=40)
def _curves(shape, mach, thickness, position):
    return polar(shape, mach, np.arange(-10.0, 15.01, 0.5), thickness, position)


def _picture(field, lines, result, view, show_lines, p_inf, t_inf):
    if view == "schlieren":
        rho = np.where(np.isnan(field["rho"]), 1.0, field["rho"])
        gy, gx = np.gradient(np.log(rho), field["y"], field["x"])
        z = np.where(np.isnan(field["rho"]), np.nan, np.hypot(gx, gy) ** 0.4)
        style = dict(colorscale=[[0, "#eef2f7"], [1, "#05080f"]], zmin=0,
                     zmax=float(np.nanpercentile(z, 99.7)) or 1.0, showscale=False, hoverinfo="skip")
    else:
        scale, title = {"p": (p_inf / 1000, "kPa"), "mach": (1.0, "Mach"), "temperature": (t_inf, "K")}[view]
        z = field[view] * scale
        style = dict(colorscale="Turbo", colorbar=dict(title=dict(text=title), thickness=14),
                     hovertemplate="x %{x:.2f}, y %{y:.2f}<br>%{z:.3f} " + title + "<extra></extra>")
    fig = go.Figure(go.Heatmap(x=field["x"], y=field["y"], z=np.round(z, 4), **style))
    if show_lines:
        seen = set()
        for kind, start, end in lines:
            shock = kind == "shock"
            name = "Shock wave" if shock else "Expansion fan"
            color = "#ef4444" if shock else ("#0891b2" if view == "schlieren" else "#ffffff")
            fig.add_trace(go.Scatter(x=[start[0], end[0]], y=[start[1], end[1]], mode="lines", name=name,
                                     line=dict(color=color, width=2.6 if shock else 0.8),
                                     legendgroup=name, showlegend=name not in seen, hoverinfo="skip"))
            seen.add(name)
    upper, lower = result["sides"]["upper"]["body"], result["sides"]["lower"]["body"] * [1, -1]
    body = np.vstack([upper, lower[::-1]])
    fig.add_trace(go.Scatter(x=body[:, 0], y=body[:, 1], mode="lines", fill="toself", fillcolor="#64748b",
                             line=dict(color="#0f172a", width=2), name="Airfoil", showlegend=False,
                             hoverinfo="skip"))
    T.style_fig(fig, 560, True)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=list(X_RANGE), title_text="x / c", constrain="domain")
    fig.update_yaxes(range=list(Y_RANGE), title_text="y / c", scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def _blunt(mach, altitude):
    atm = isa_atmosphere(altitude)
    r = bow_shock(mach)
    T.kpi_row([
        T.kpi("Shock stand-off", f"{r['standoff'] / r['radius']:.2f}", "× radius", "gap ahead of the nose", "accent"),
        T.kpi("Nose pressure", f"{r['stagnation_p'] * atm.pressure_pa / 1000:.1f}", "kPa",
              f"{r['stagnation_p']:.1f} × free stream", "warn"),
        T.kpi("Nose temperature", f"{r['stagnation_t'] * atm.temperature_k:.0f}", "K", "ideal gas", "violet"),
        T.kpi("Mach after normal shock", f"{r['mach_behind']:.3f}", "", f"pressure jump {r['p_ratio']:.2f}×", "ok"),
    ])
    phi = np.linspace(0, 2 * np.pi, 121)
    keep = r["x"] <= 1.4
    fig = go.Figure([
        go.Scatter(x=r["x"][keep], y=r["y"][keep], mode="lines", name="Bow shock",
                   line=dict(color="#ef4444", width=4)),
        go.Scatter(x=r["radius"] * np.cos(phi), y=r["radius"] * np.sin(phi), mode="lines", fill="toself",
                   fillcolor="#64748b", line=dict(color="#e2e8f0"), name="Nose (cylinder)"),
    ])
    for y in np.linspace(-0.9, 0.9, 7):
        end = float(np.interp(y, r["y"], r["x"]))
        fig.add_annotation(x=min(end, 1.0) - 0.04, y=y, ax=-1.15, ay=y, axref="x", ayref="y", text="",
                           arrowhead=2, arrowcolor=C["cyan"], arrowwidth=1.4)
    T.style_fig(fig, 520, True)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[-1.2, 1.4], constrain="domain")
    fig.update_yaxes(range=[-1.0, 1.0], scaleanchor="x", scaleratio=1, constrain="domain")
    T.show_fig(fig)
    st.caption("A blunt body pushes a detached, curved shock ahead of itself. Shape and distance come from "
               "Billig's correlation. The flow between the shock and the body is not computed.")
    angle = np.linspace(-90, 90, 91)
    _show(go.Figure(_line(angle, r["cp_max"] * np.cos(np.radians(angle))**2, "Cp", C["amber"])),
          "angle from the nose (deg)", "Cp", "Surface pressure (modified Newtonian estimate)", 300, False)
    st.metric("Wave drag coefficient (front half, per diameter)", f"{r['cd']:.3f}")


def render_shock():
    T.hero("Design lab", "Shockwaves", "Supersonic flow: oblique shocks, expansion fans and bow shocks.")
    c1, c2, c3 = st.columns(3)
    shape = c1.selectbox("Shape", SHAPES + [BLUNT], key=_init("k_s_shape", SHAPES[0]))
    mach = c2.slider("Mach number", 1.3, 5.0, step=0.05, key=_init("k_s_mach", 2.0))
    altitude = c3.number_input("Altitude (m)", 0, 20000, step=500, key=_init("k_s_alt", 10000),
                               help="Sets free-stream pressure and temperature (standard atmosphere)")
    if shape == BLUNT:
        _blunt(mach, altitude)
        return
    c1, c2, c3 = st.columns(3)
    alpha = c1.slider("Angle of attack (deg)", -15.0, 15.0, step=0.5, key=_init("k_s_alpha", 4.0))
    thickness, position = 0.0, 0.5
    if shape != "Flat plate":
        thickness = c2.slider("Thickness (% chord)", 2, 20, key=_init("k_s_thick", 8)) / 100
    if shape == "Diamond wedge":
        position = c3.slider("Thickest point (x/c)", 0.2, 0.8, step=0.05, key=_init("k_s_pos", 0.5))
    c1, c2 = st.columns([3, 1])
    view = VIEWS[c1.radio("Picture", list(VIEWS), horizontal=True, key=_init("k_s_view", next(iter(VIEWS))))]
    show_lines = c2.toggle("Draw wave lines", key=_init("k_s_lines", True))
    atm = isa_atmosphere(altitude)
    try:
        result, field, lines = _solve(shape, mach, alpha, thickness, position)
    except Detached as err:
        T.callout("warn", f"<b>The shock detaches or the flow turns subsonic.</b> {T.esc(str(err))} "
                          f"The largest attached turn at Mach {mach:.2f} is "
                          f"{np.degrees(max_deflection(mach)[0]):.1f}°. Raise the Mach number, or reduce "
                          "the angle of attack or thickness. Choose Blunt nose to see a detached shock.")
    else:
        T.show_fig(_picture(field, lines, result, view, show_lines, atm.pressure_pa, atm.temperature_k))
        st.caption("Red lines are shock waves (sudden compression). Fans of thin lines are expansions. "
                   "Waves are not allowed to interact, so the picture is approximate far from the airfoil.")
        linear = linear_theory(shape, mach, alpha, thickness, position)
        T.kpi_row([
            T.kpi("Lift coefficient", f"{result['cl']:.4f}", "", f"linear theory {linear[0]:.4f}", "accent"),
            T.kpi("Wave drag coefficient", f"{result['cd']:.4f}", "", f"linear theory {linear[1]:.4f}", "warn"),
            T.kpi("Moment (c/4)", f"{result['cm']:.4f}", "", "nose-up positive", "violet"),
            T.kpi("L / D", f"{result['l_over_d']:.2f}" if np.isfinite(result["l_over_d"]) else "–",
                  "", "no skin friction", "ok"),
        ])
        rows = []
        for side, flip in (("upper", 1), ("lower", -1)):
            states = result["sides"][side]["states"]
            if shape == "Biconvex":
                picks = [("front", states[0]), ("rear", states[-1])]
            elif len(states) == 2:
                picks = [("front face", states[0]), ("rear face", states[1])]
            else:
                picks = [("surface", states[0])]
            for where, s in picks:
                rows.append((f"{side.title()} {where}",
                             [f"{s.mach:.3f}", f"{s.p * atm.pressure_pa / 1000:.2f}",
                              f"{s.temperature * atm.temperature_k:.1f}", f"{flip * np.degrees(s.theta):+.2f}"], None))
        T.section("Flow next to the surface", f"free stream: Mach {mach:.2f}, {atm.pressure_pa / 1000:.2f} kPa, "
                                              f"{atm.temperature_k:.1f} K")
        T.table(["Mach", "Pressure (kPa)", "Temperature (K)", "Flow angle (deg)"], rows)
        waves = []
        for side, flip in (("Upper", 1), ("Lower", -1)):
            first = result["sides"][side.lower()]["waves"]
            if first and np.allclose(first[0]["origin"], result["sides"][side.lower()]["body"][0]):
                kind = first[0]["kind"]
                angle = np.degrees(first[0]["rays"][0][0])
                waves.append(f"{side}: {'shock' if kind == 'shock' else 'expansion'} at "
                             f"{angle:.1f}° from the free stream")
        if waves:
            st.caption("Leading-edge waves. " + ". ".join(waves) + ".")
        fig = go.Figure([_line(result["surface"][s]["x"], result["surface"][s]["cp"], n, c) for s, n, c in
                         (("upper", "Upper", C["cyan"]), ("lower", "Lower", C["amber"]))])
        fig.update_yaxes(autorange="reversed")
        _show(fig, "x / c", "Cp (negative up)", "Surface pressure", 340)

    T.section("Cl, Cd and Cm vs angle of attack", "−10° to +15°, gaps mean the shock detaches")
    data = _curves(shape, mach, thickness, position)
    for column, (key, label, color) in zip(st.columns(3), (
            ("cl", "Cl", C["cyan"]), ("cd", "Cd (wave)", C["amber"]), ("cm", "Cm (c/4)", C["violet"]))):
        with column:
            fig = go.Figure([_line(data["alpha"], data[key], "Shock-expansion", color)])
            if key != "cm":
                fig.add_trace(_line(data["alpha"], data[f"{key}_linear"], "Linear theory", C["muted"], "dot"))
            _show(fig, "α (deg)", label, label, 320)
