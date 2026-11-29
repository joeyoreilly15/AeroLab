"""AeroLab - 3D turn circles between two aircraft (inside Performance -> Two-circle fight)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.turncircles import (circle_centres, cylinder_mesh, relative_history, ring, summary,
                              telemetry)
from data.aircraft import AIRCRAFT
from ui import theme as T

KT = 1.0 / 0.514444           # m/s -> knots
CAMERAS = {
    "Oblique": dict(eye=dict(x=1.35, y=-1.55, z=0.95)),
    "Top down": dict(eye=dict(x=0.0, y=0.01, z=2.4), up=dict(x=0, y=1, z=0)),
    "Side": dict(eye=dict(x=0.0, y=-2.4, z=0.25)),
    "Behind blue": dict(eye=dict(x=-2.2, y=-0.6, z=0.7)),
}
SKY = "#3d506b"               # scene background, close to the Tacview look
GRID = "rgba(255,255,255,0.12)"
BLUE, RED = "#4d7cff", "#ff4d5e"


def _init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def _label(name, tel):
    return (f"<b>{name}</b><br>M {tel['mach']:.2f} · {tel['n']:.1f} g<br>"
            f"AOA {tel['aoa']:.1f}°<br>Es {tel['energy_height']:,.0f} m")


def _plane_trace(p, z, text, color):
    return go.Scatter3d(x=[p[0]], y=[p[1]], z=[z], mode="markers+text", text=[text], textposition="top center",
                        textfont=dict(color="#ffffff", size=11), showlegend=False, hoverinfo="skip",
                        marker=dict(size=7, color=color, symbol="diamond", line=dict(color="#ffffff", width=1)))


def _dynamic(fight, i, zs, depth, tels, names, nose_len):
    """The five traces that move: two aircraft, two drop lines, line of sight, nose vectors."""
    pa, pb = fight["a"][i], fight["b"][i]
    ha, hb = fight["heading_a"][i], fight["heading_b"][i]
    rng = float(np.hypot(*(pb - pa)))
    drops = go.Scatter3d(
        x=[pa[0], pa[0], None, pb[0], pb[0]], y=[pa[1], pa[1], None, pb[1], pb[1]],
        z=[zs[0], zs[0] - depth, None, zs[1], zs[1] - depth], mode="lines", showlegend=False,
        hoverinfo="skip", line=dict(color="rgba(255,255,255,0.55)", width=2))
    los = go.Scatter3d(
        x=[pa[0], (pa[0] + pb[0]) / 2, pb[0]], y=[pa[1], (pa[1] + pb[1]) / 2, pb[1]],
        z=[zs[0], (zs[0] + zs[1]) / 2, zs[1]], mode="lines+text", text=["", f"range {rng:,.0f} m", ""],
        textposition="bottom center", textfont=dict(color="#ffe28a", size=11), showlegend=False,
        hoverinfo="skip", line=dict(color="#ffe28a", width=2, dash="dash"))
    noses = go.Scatter3d(
        x=[pa[0], pa[0] + nose_len * np.cos(ha), None, pb[0], pb[0] + nose_len * np.cos(hb)],
        y=[pa[1], pa[1] + nose_len * np.sin(ha), None, pb[1], pb[1] + nose_len * np.sin(hb)],
        z=[zs[0], zs[0], None, zs[1], zs[1]], mode="lines", showlegend=False, hoverinfo="skip",
        line=dict(color="#ff6b6b", width=5))
    return [_plane_trace(pa, zs[0], _label(names[0], tels[0]), BLUE),
            _plane_trace(pb, zs[1], _label(names[1], tels[1]), RED), drops, los, noses]


def figure_3d(fight, states, tels, names, altitude, offset, depth, camera):
    """Two turn cylinders with moving aircraft. Returns a Plotly figure with animation frames."""
    ca, cb = circle_centres(fight, *states)
    zs = (altitude + offset / 2, altitude - offset / 2)
    traces = []
    for centre, state, z, color in ((ca, states[0], zs[0], BLUE), (cb, states[1], zs[1], RED)):
        X, Y, Z, fade = cylinder_mesh(centre, state["radius"], z, depth)
        traces.append(go.Surface(x=X, y=Y, z=Z, surfacecolor=fade, cmin=0, cmax=1, showscale=False,
                                 colorscale=[[0, "#9db0c6"], [1, color]], opacity=0.22, hoverinfo="skip",
                                 lighting=dict(ambient=1, diffuse=0, specular=0), showlegend=False))
        theta = np.linspace(0, 2 * np.pi, 73)[:-1]
        lx, ly, lz = [], [], []
        for th in theta:
            lx += [centre[0] + state["radius"] * np.cos(th)] * 2 + [None]
            ly += [centre[1] + state["radius"] * np.sin(th)] * 2 + [None]
            lz += [z - depth, z, None]
        traces.append(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", showlegend=False, hoverinfo="skip",
                                   line=dict(color=color, width=1), opacity=0.4))
        x, y, zz = ring(centre, state["radius"], z)
        traces.append(go.Scatter3d(x=x, y=y, z=zz, mode="lines", showlegend=False, hoverinfo="skip",
                                   line=dict(color="#ffffff", width=4)))
        x, y, zz = ring(centre, state["radius"], z - depth)
        traces.append(go.Scatter3d(x=x, y=y, z=zz, mode="lines", showlegend=False, hoverinfo="skip",
                                   line=dict(color=color, width=2, dash="dot")))
    first = len(traces)
    t = fight["t"]
    nose = 0.35 * max(s["radius"] for s in states)
    picks = list(range(0, len(t), max(int(len(t) / 90), 1)))
    traces += _dynamic(fight, 0, zs, depth, tels, names, nose)
    fig = go.Figure(traces)
    fig.frames = [go.Frame(data=_dynamic(fight, i, zs, depth, tels, names, nose),
                           traces=list(range(first, first + 5)), name=f"{t[i]:.1f}") for i in picks]
    play = dict(frame=dict(duration=int(1000 * (t[picks[1]] - t[0]) / 3) if len(picks) > 1 else 60, redraw=True),
                transition=dict(duration=0), fromcurrent=True, mode="immediate")
    T.style_fig(fig, 680, False)
    axis = dict(backgroundcolor=SKY, gridcolor=GRID, zerolinecolor=GRID, showbackground=True,
                color="#dbe6f5", tickfont=dict(size=10))
    xy = np.vstack([fight["a"], fight["b"], ca + states[0]["radius"], ca - states[0]["radius"],
                    cb + states[1]["radius"], cb - states[1]["radius"]])
    pad = 0.08 * float((xy.max(0) - xy.min(0)).max())
    fig.update_layout(
        hovermode="closest", margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(aspectmode="data", camera=CAMERAS[camera], bgcolor=SKY,
                   xaxis=dict(axis, title_text="east-west (m)", range=[xy[:, 0].min() - pad, xy[:, 0].max() + pad]),
                   yaxis=dict(axis, title_text="north-south (m)", range=[xy[:, 1].min() - pad, xy[:, 1].max() + pad]),
                   zaxis=dict(axis, title_text="altitude (m)")),
        uirevision=camera,
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.02, xanchor="left", bgcolor="#e2e8f0",
                          font=dict(color="#0f172a"), buttons=[
                              dict(label="▶ Play", method="animate", args=[None, play]),
                              dict(label="Pause", method="animate", args=[[None], dict(
                                  mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(pad=dict(t=10), currentvalue=dict(prefix="Time: ", suffix=" s"), steps=[
            dict(label=f"{t[i]:.1f}", method="animate",
                 args=[[f"{t[i]:.1f}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
            for i in picks])])
    return fig


def _knots(v):
    return f"{v:.0f} m/s ({v * KT:.0f} kt)"


def _telemetry_table(labels, tels):
    rows = [
        ("True airspeed", [_knots(x["tas"]) for x in tels], None),
        ("Mach", [f"{x['mach']:.2f}" for x in tels], None),
        ("Angle of attack (°)", [f"{x['aoa']:.1f}" for x in tels], None),
        ("Load factor (g)", [f"{x['n']:.1f}" for x in tels], int(np.argmax([x["n"] for x in tels]))
         if abs(tels[0]["n"] - tels[1]["n"]) > 1e-9 else None),
        ("Turn rate (°/s)", [f"{x['rate']:.1f}" for x in tels], int(np.argmax([x["rate"] for x in tels]))
         if abs(tels[0]["rate"] - tels[1]["rate"]) > 1e-9 else None),
        ("Turn radius (m)", [f"{x['radius']:,.0f}" for x in tels], int(np.argmin([x["radius"] for x in tels]))
         if abs(tels[0]["radius"] - tels[1]["radius"]) > 1e-9 else None),
        ("Circle diameter (m)", [f"{x['diameter']:,.0f}" for x in tels], None),
        ("Time for a full circle (s)", [f"{x['circle_time']:.1f}" for x in tels], None),
        ("Energy rate Ps (m/s)", [f"{x['ps']:+.0f}" for x in tels], None),
        ("Energy height Es (m)", [f"{x['energy_height']:,.0f}" for x in tels], None),
        ("Limited by", [x["limit"] for x in tels], None),
    ]
    T.table(labels, rows)


def _relative_charts(fight, rel, labels):
    t = rel["t"]
    c1, c2 = st.columns(2)
    fig = go.Figure([go.Scatter(x=t, y=rel["range"], name="Range", line=dict(color="#ffe28a", width=3),
                                hovertemplate="%{y:,.0f} m"),
                     go.Scatter(x=t, y=rel["closure"], name="Closure rate (m/s)", yaxis="y2",
                                line=dict(color="#a78bfa", width=2, dash="dot"), hovertemplate="%{y:,.0f} m/s")])
    fig.update_layout(title_text="Range and closure rate", yaxis2=dict(overlaying="y", side="right",
                                                                       title_text="closure (m/s)", showgrid=False))
    fig.update_xaxes(title_text="time (s)")
    fig.update_yaxes(title_text="range (m)")
    with c1:
        T.show_fig(T.style_fig(fig, 340))
    fig = go.Figure([go.Scatter(x=t, y=rel["angle_off_a"], name=f"{labels[0]} nose to opponent",
                                line=dict(color=BLUE, width=3), hovertemplate="%{y:.0f}°"),
                     go.Scatter(x=t, y=rel["angle_off_b"], name=f"{labels[1]} nose to opponent",
                                line=dict(color=RED, width=3), hovertemplate="%{y:.0f}°"),
                     go.Scatter(x=t, y=rel["crossing"], name="Heading difference",
                                line=dict(color="#94a3b8", width=2, dash="dot"), hovertemplate="%{y:.0f}°")])
    fig.update_layout(title_text="Angle-off (0° = nose on the other aircraft)")
    fig.update_xaxes(title_text="time (s)")
    fig.update_yaxes(title_text="degrees", range=[0, 180], dtick=30)
    with c2:
        T.show_fig(T.style_fig(fig, 340))


def render_turn_circles_3d(fight, states, masses, names, altitude, labels):
    """Tacview-style 3D turn cylinders plus telemetry and range / angle-off between the two aircraft."""
    short = [AIRCRAFT[n].short for n in names]
    tels = [telemetry(AIRCRAFT[n], m, altitude, s) for n, m, s in zip(names, masses, states)]
    c1, c2, c3 = st.columns(3)
    camera = c1.radio("Camera", list(CAMERAS), horizontal=True, key=_init("k_t3_cam", "Oblique"))
    offset = c2.slider("Altitude offset between the two (m, picture only)", 0, 1000, step=50,
                       key=_init("k_t3_off", 150))
    depth = c3.slider("Cylinder depth (m, picture only)", 300, 3000, step=100, key=_init("k_t3_depth", 1200))
    T.show_fig(figure_3d(fight, states, tels, short, altitude, offset, depth, camera))
    st.caption("Each cylinder is that aircraft's level turn circle, drawn downward from the aircraft. The yellow "
               "dashed line is the line of sight with its range. Red stubs show where each nose points. "
               "Drag to rotate, scroll to zoom, press Play to fly both. The altitude offset and depth change only "
               "the picture: both turns are calculated at the same fight altitude.")

    info = summary(fight, *states)
    T.kpi_row([
        T.kpi("Blue turn radius", f"{states[0]['radius']:,.0f}", " m", labels[0], "accent"),
        T.kpi("Red turn radius", f"{states[1]['radius']:,.0f}", " m", labels[1], "bad"),
        T.kpi("Distance between circle centres", f"{info['centre_gap']:,.0f}", " m",
              "equals the two radii added: the circles touch", "violet"),
        T.kpi("Closest approach after the merge", f"{info['min_range']:,.0f}", " m",
              f"at {info['min_range_t']:.0f} s", "warn"),
    ])
    T.section("Telemetry", "steady level turn of each aircraft, like the Tacview side panels")
    _telemetry_table(labels, tels)
    T.section("Range and angle between the two aircraft", "over the whole simulated fight")
    _relative_charts(fight, relative_history(fight), labels)
    st.caption("Angle-off is measured between an aircraft's nose and the straight line to its opponent. "
               "AOA comes from the app's illustrative lift curve, so it is not real aircraft data. "
               "Es = altitude + V²/2g, the energy the aircraft holds expressed as a height.")
