"""AeroLab - Performance and V-n Diagram pages."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.performance import (performance_sweep, service_ceiling, summary,
                              vn_envelope)
from ui import theme as T
from ui.fight_view import render_two_circle
from ui.theme import C


def _line(x, y, name, color, dash=None):
    return go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=3, dash=dash),
                      hovertemplate="%{y:,.2f}")


def _chart(traces, title, ytitle):
    fig = go.Figure(traces)
    fig.update_layout(title_text=title)
    fig.update_xaxes(title_text="True airspeed (m/s)")
    fig.update_yaxes(title_text=ytitle)
    T.show_fig(T.style_fig(fig, 360))


def render_performance(inp):
    single, fight = st.tabs(["This aircraft", "Two-circle fight, fuel and flight time"])
    with single:
        _single_performance(inp)
    with fight:
        render_two_circle(inp)


def _single_performance(inp):
    ac = inp.ac
    T.hero("Thrust-limited performance", "Performance",
           "Can the engines deliver what the wing demands?",
           chips=[("Aircraft", ac.short), ("Mass", f"{inp.mass:,.0f} kg"),
                  ("Altitude", f"{inp.altitude:,.0f} m"), ("Wing", f"{inp.wing_area:.1f} m²")])
    T.callout("warn", "<b>Illustrative thrust model.</b> Thrust values are teaching numbers, thrust does not "
                      "change with Mach, and results stop at Mach 0.8.")
    ab = st.toggle("Afterburner", value=False)
    info = summary(ac, inp.mass, inp.altitude, inp.wing_area, ab)
    if info is None:
        T.callout("bad", "<b>No flyable speed.</b> Stall speed is above the Mach 0.8 limit. "
                         "Lower the altitude or mass.")
        return
    s = performance_sweep(ac, inp.mass, inp.altitude, inp.wing_area, ab)
    ceiling, capped = service_ceiling(ac, inp.mass, inp.wing_area, ab)

    if info["v_max"] is None:
        vmax, vmax_sub = "—", "thrust below drag at every speed"
    elif info["at_mach_limit"]:
        vmax, vmax_sub = f"≥ {s['v_top']:.0f}", "thrust still exceeds drag at Mach 0.8"
    else:
        vmax, vmax_sub = f"{info['v_max']:.0f}", "highest speed with thrust ≥ drag"
    if ceiling is None:
        ceil_text = "—"
    else:
        ceil_text = ("≥ " if capped else "") + f"{ceiling:,.0f}"

    T.kpi_row([
        T.kpi("Thrust-to-weight", f"{info['thrust_to_weight']:.2f}", "", "at this altitude", "accent"),
        T.kpi("Max level speed", vmax, "m/s", vmax_sub, "warn"),
        T.kpi("Max excess power", f"{info['max_ps']:.0f}", "m/s", f"at {info['v_max_ps']:.0f} m/s", "ok"),
    ])
    turn_sub = "cannot sustain a turn" if info["v_max_turn"] is None else f"at {info['v_max_turn']:.0f} m/s"
    T.kpi_row([
        T.kpi("Best sustained turn", f"{info['max_turn']:.1f}", "°/s", turn_sub, "violet"),
        T.kpi("Service ceiling", ceil_text, "m", "excess power of 0.5 m/s, subsonic model", "violet"),
    ])

    v = s["v"]
    c1, c2 = st.columns(2)
    with c1:
        _chart([_line(v, s["thrust"] / 1000, "Thrust available", C["green"]),
                _line(v, s["drag"] / 1000, "Drag (thrust required)", C["amber"])],
               "Thrust available and required", "Force (kN)")
        _chart([_line(v, s["turn_rate"], "Sustained turn rate", C["violet"])],
               "Sustained turn rate", "deg/s")
    with c2:
        _chart([_line(v, s["ps"], "Ps at 1 g", C["cyan"])],
               "Specific excess power", "Ps (m/s)")
        _chart([_line(v, s["n_sust"], "Sustained load factor", C["pink"])],
               "Sustained load factor", "n (g)")

    T.section("Specific excess power map", "1 g. Positive = can climb or accelerate")
    heights = np.linspace(0, 18000, 73)
    speeds = np.linspace(50, 290, 97)
    grid = np.full((heights.size, speeds.size), np.nan)
    for i, h in enumerate(heights):
        row = performance_sweep(ac, inp.mass, float(h), inp.wing_area, ab)
        if row["v"].size:
            grid[i] = np.interp(speeds, row["v"], row["ps"], left=np.nan, right=np.nan)
    fig = go.Figure(go.Contour(x=speeds, y=heights, z=grid, colorscale="Turbo",
                               colorbar=dict(title=dict(text="Ps (m/s)")),
                               hovertemplate="%{x:.0f} m/s, %{y:.0f} m<br>Ps %{z:.0f} m/s<extra></extra>"))
    fig.add_trace(go.Scatter(x=[inp.airspeed], y=[inp.altitude], mode="markers", name="You",
                             marker=dict(color="#ffffff", size=12)))
    fig.update_xaxes(title_text="True airspeed (m/s)")
    fig.update_yaxes(title_text="Altitude (m)")
    fig.update_layout(hovermode="closest")
    T.show_fig(T.style_fig(fig, 480, legend=False))

    data = pd.DataFrame({"Airspeed (m/s)": v, "Thrust (N)": s["thrust"], "Drag (N)": s["drag"],
                         "Ps (m/s)": s["ps"], "Sustained n": s["n_sust"], "Turn rate (deg/s)": s["turn_rate"]})
    st.download_button("Download data (CSV)", data=data.to_csv(index=False),
                       file_name="aerolab_performance.csv", mime="text/csv")
    with st.expander("Equations and assumptions"):
        st.latex(r"T = T_{SL}\left(\rho/\rho_{SL}\right)^{0.7} \qquad P_s = \frac{(T-D)\,V}{W}")
        st.latex(r"n_{sust} = \frac{qS}{W}\sqrt{\frac{T/(qS) - C_{D0}}{k}}")
        st.markdown("The sustained load factor is also capped by the lift limit and the structural limit. "
                    "Ps measures energy gain rate. At high values it is not an exact steady climb rate, "
                    "because the model assumes level-flight drag.")


def render_vn(inp):
    ac = inp.ac
    env = vn_envelope(ac, inp.mass, inp.altitude, inp.wing_area)
    T.hero("Maneuver envelope", "V-n Diagram", "Which load factors can the wing and structure support?",
           chips=[("Aircraft", ac.short), ("Mass", f"{inp.mass:,.0f} kg"),
                  ("Altitude", f"{inp.altitude:,.0f} m")])
    T.callout("info", "<b>Illustrative limits.</b> Structural g limits and negative lift are assumed values. "
                      "Gust loads are not modeled.")
    corner_ok = env["v_corner"] <= env["v_top"]
    T.kpi_row([
        T.kpi("1 g stall speed", f"{env['v_stall']:.0f}", "m/s", "lowest level-flight speed", "bad"),
        T.kpi("Corner speed", f"{env['v_corner']:.0f}", "m/s",
              "lift and structural limits meet" if corner_ok else "beyond the Mach 0.8 limit", "accent"),
        T.kpi("Structural limits", f"{ac.n_min:+.1f} / {ac.n_max:+.1f}", "g", "illustrative", "warn"),
    ])
    v = env["v"]
    fig = go.Figure([_line(v, env["n_pos"], "Positive limit", C["cyan"]),
                     _line(v, env["n_neg"], "Negative limit", C["violet"])])
    fig.add_trace(go.Scatter(x=[v[-1], v[-1]], y=[env["n_neg"][-1], env["n_pos"][-1]], mode="lines",
                             name="Mach 0.8", line=dict(color=C["amber"], dash="dash")))
    fig.add_hline(y=1, line_dash="dot", line_color="#ffffff", line_width=1)
    n_now = 1.0 / np.cos(np.radians(inp.bank))
    fig.add_trace(go.Scatter(x=[inp.airspeed], y=[n_now], mode="markers", name="You",
                             marker=dict(color="#ffffff", size=12)))
    fig.update_xaxes(title_text="True airspeed (m/s)")
    fig.update_yaxes(title_text="Load factor n (g)")
    T.show_fig(T.style_fig(fig, 480))
    st.caption("The white dot uses your airspeed and the load factor for your bank angle.")
    with st.expander("Equations"):
        st.latex(r"n_{max}(V) = \min\left(\frac{\rho V^2 S\,C_{L,max}}{2W},\; n_{struct}\right)")
        st.latex(r"V_{corner} = \sqrt{\frac{2\,n_{struct}\,W}{\rho\,S\,C_{L,max}}}")
