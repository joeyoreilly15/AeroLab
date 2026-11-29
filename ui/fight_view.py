"""AeroLab - two-circle turn fight (Performance page) and the Dogfight page."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.aero import G0
from core.performance import thrust_available
from core.turnfight import MAXIMUM, SUSTAINED, best_speed, cruise, turn_state, two_circle
from data.aircraft import AIRCRAFT
from data.combat import FEATURES, FUEL_KG
from ui import theme as T
from ui.theme import C
from ui.turn3d_view import render_turn_circles_3d

NAMES = list(AIRCRAFT)


def _init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def _pair(prefix):
    c1, c2 = st.columns(2)
    a = c1.selectbox("Blue aircraft", NAMES, key=_init(f"{prefix}_a", NAMES[0]))
    b = c2.selectbox("Red aircraft", NAMES, key=_init(f"{prefix}_b", NAMES[2]))
    return a, b


@st.cache_data(show_spinner=False, max_entries=200)
def _best(name, mass, altitude, mode, ab):
    return best_speed(AIRCRAFT[name], mass, altitude, mode, ab)


def _animation(fight, labels, colors):
    t = fight["t"]
    step = max(int(len(t) / 90), 1)
    picks = list(range(0, len(t), step))

    def planes(i):
        out = []
        for key, label, color in zip(("a", "b"), labels, colors):
            p, h = fight[key][i], fight[f"heading_{key}"][i]
            out.append(go.Scatter(x=[p[0]], y=[p[1]], mode="markers", name=label,
                                  marker=dict(symbol="arrow", size=20, color=color, angle=90 - np.degrees(h),
                                              line=dict(color="#ffffff", width=1))))
        out.append(go.Scatter(x=[fight["a"][i][0], fight["b"][i][0]], y=[fight["a"][i][1], fight["b"][i][1]],
                              mode="lines", name="Line of sight", line=dict(color="#94a3b8", width=1, dash="dot")))
        return out

    trails = [go.Scatter(x=fight[k][:, 0], y=fight[k][:, 1], mode="lines", showlegend=False, hoverinfo="skip",
                         line=dict(color=color, width=2)) for k, color in zip(("a", "b"), colors)]
    fig = go.Figure(trails + planes(0))
    fig.frames = [go.Frame(data=planes(i), traces=[2, 3, 4], name=f"{t[i]:.1f}") for i in picks]
    play = dict(frame=dict(duration=int(1000 * step * (t[1] - t[0]) / 4), redraw=False),
                transition=dict(duration=0), fromcurrent=True, mode="immediate")
    T.style_fig(fig, 620)
    fig.update_layout(
        hovermode="closest",
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.1, xanchor="left", bgcolor="#e2e8f0",
                          font=dict(color="#0f172a"), buttons=[
                              dict(label="▶ Play (4×)", method="animate", args=[None, play]),
                              dict(label="Pause", method="animate", args=[[None], dict(mode="immediate",
                                   frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(pad=dict(t=40), currentvalue=dict(prefix="Time: ", suffix=" s"), steps=[
            dict(label=f"{t[i]:.1f}", method="animate",
                 args=[[f"{t[i]:.1f}"], dict(mode="immediate", frame=dict(duration=0, redraw=False))])
            for i in picks])],
        margin=dict(t=70, b=20), legend=dict(y=1.04, yref="paper", x=1, xanchor="right"))
    xy = np.vstack([fight["a"], fight["b"]])
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.08 * (hi - lo).max()
    fig.update_xaxes(range=[lo[0] - pad, hi[0] + pad], title_text="metres", constrain="domain")
    fig.update_yaxes(range=[lo[1] - pad, hi[1] + pad], title_text="metres", scaleanchor="x", scaleratio=1)
    return fig


def render_two_circle(inp):
    T.callout("warn", "<b>Illustrative comparison.</b> Thrust, mass, drag and fuel-use numbers are teaching values, "
                      "so this does not show which real aircraft would win.")
    names = _pair("k_tc")
    c1, c2, c3 = st.columns(3)
    altitude = c1.slider("Fight altitude (m)", 0, 12000, step=250, key=_init("k_tc_alt", 4000))
    mode = c2.radio("Turn type", [SUSTAINED, MAXIMUM], key=_init("k_tc_mode", SUSTAINED))
    ab = c3.toggle("Afterburner", key=_init("k_tc_ab", True))
    fuel_pct = c3.slider("Fuel on board (% of internal)", 10, 100, step=5, key=_init("k_tc_fuel", 60))

    states, masses, fuels = [], [], []
    for column, name, side in zip(st.columns(2), names, ("Blue", "Red")):
        ac = AIRCRAFT[name]
        mass = column.number_input(f"{side}: {ac.short} mass (kg)", 5000, 45000, step=250,
                                   key=_init(f"k_tc_mass_{side}_{name}", int(ac.ref_mass_kg)))
        best = _best(name, mass, altitude, mode, ab)
        use_best = column.toggle(f"{side}: fly at best turn-rate speed", key=_init(f"k_tc_best_{side}", True))
        if use_best:
            speed = best
            if best:
                column.caption(f"Best speed: {best:.0f} m/s")
        else:
            speed = column.slider(f"{side}: speed (m/s)", 80, 330, step=5, key=_init(f"k_tc_v_{side}", 180))
        state = (turn_state(ac, mass, altitude, speed, mode, ab) if speed
                 else dict(ok=False, reason="no speed allows a level turn"))
        if not state["ok"]:
            column.error(f"{ac.short}: {state['reason']}.")
        states.append(state)
        masses.append(mass)
        fuels.append(FUEL_KG[name] * fuel_pct / 100)
    short = [AIRCRAFT[n].short for n in names]
    labels = [f"Blue {short[0]}", f"Red {short[1]}"]
    colors = [C["cyan"], "#f87171"]

    if all(s["ok"] for s in states):
        fight = two_circle(*states)
        T.section("Two-circle fight", "head-on merge, both turn left; press Play")
        view_top, view_3d = st.tabs(["Top view", "3D turn circles"])
        with view_top:
            T.show_fig(_animation(fight, labels, colors))
        with view_3d:
            render_turn_circles_3d(fight, states, masses, names, altitude, labels)
        a, b = states
        faster = 0 if a["rate"] >= b["rate"] else 1
        gap = abs(a["rate"] - b["rate"]) * states[faster]["circle_time"]
        nose = [fight["nose_a"], fight["nose_b"]]
        first = "neither within the time shown" if nose == [None, None] else (
            "both together" if nose[0] == nose[1] else
            labels[0 if nose[1] is None or (nose[0] is not None and nose[0] < nose[1]) else 1])
        T.kpi_row([
            T.kpi("Faster turn rate", labels[faster], "", f"by {abs(a['rate'] - b['rate']):.1f}°/s", "accent"),
            T.kpi("Tighter circle", labels[0 if a["radius"] <= b["radius"] else 1], "",
                  f"by {abs(a['radius'] - b['radius']):,.0f} m radius", "ok"),
            T.kpi("Angle gained per circle", f"{gap:.0f}", "°", "by the faster-turning aircraft", "violet"),
            T.kpi("Nose within 10° first", first, "", "geometry only", "warn"),
        ])

        def row(label, fmt, key, best_is_max=True, values=None):
            v = values or [s[key] for s in states]
            best = None if abs(v[0] - v[1]) < 1e-9 else int(np.argmax(v) if best_is_max else np.argmin(v))
            return (label, [fmt.format(x) for x in v], best)

        T.table(labels, [
            row("Speed (m/s)", "{:.0f}", "speed", values=None)[:2] + (None,),
            row("Turn radius (m)", "{:,.0f}", "radius", False),
            row("Turn rate (°/s)", "{:.1f}", "rate"),
            row("Time for a full circle (s)", "{:.1f}", "circle_time", False),
            row("Load factor (g)", "{:.1f}", "n"),
            ("Limited by", [s["limit"] for s in states], None),
            row("Energy rate Ps (m/s)", "{:+.0f}", "ps"),
            row("Fuel flow (kg/min)", "{:.0f}", None, False, [s["fuel_flow"] * 60 for s in states]),
            row("Fuel per circle (kg)", "{:.0f}", None, False,
                [s["fuel_flow"] * s["circle_time"] for s in states]),
            row("Minutes of turning on this fuel", "{:.1f}", None, True,
                [f / s["fuel_flow"] / 60 for f, s in zip(fuels, states)]),
        ])
        if mode == MAXIMUM:
            st.caption("Maximum turns are momentary: a negative Ps means the aircraft is slowing, so it could not "
                       "hold the circle drawn.")

    T.section("Cruise fuel and flight time", "level flight on dry thrust, no climb, wind or reserves beyond the setting")
    c1, c2, c3 = st.columns(3)
    cruise_alt = c1.slider("Cruise altitude (m)", 0, 14000, step=500, key=_init("k_cr_alt", 10000))
    cruise_v = c2.slider("Cruise speed (m/s)", 100, 280, step=5, key=_init("k_cr_v", 220))
    reserve = c3.slider("Fuel kept in reserve (%)", 0, 40, step=5, key=_init("k_cr_res", 10)) / 100
    results = [cruise(AIRCRAFT[n], m, cruise_alt, cruise_v, f, reserve) for n, m, f in zip(names, masses, fuels)]
    cells = lambda fn: [fn(r, i) if r["ok"] else r["reason"] for i, r in enumerate(results)]
    T.table(labels, [
        ("Fuel on board (kg)", [f"{f:,.0f}" for f in fuels], None),
        ("Fuel flow (kg/h)", cells(lambda r, i: f"{r['fuel_flow'] * 3600:,.0f}"), None),
        ("Flight time", cells(lambda r, i: f"{int(r['hours'])} h {int(r['hours'] % 1 * 60):02d} min"), None),
        ("Range in still air (km)", cells(lambda r, i: f"{r['range_km']:,.0f}"), None),
    ])
    st.caption("Fuel use assumes illustrative engine values and a fixed mass. Do not treat range or time as "
               "real aircraft data.")


# ------------------------------------------------------------------ dogfight
def visibility_grid(setup, step=2):
    """(azimuth, elevation, visible) for a simplified cockpit. Azimuth 0 = straight ahead."""
    az = np.arange(-180, 180 + step, step)
    el = np.arange(-60, 90 + step, step)
    A, E = np.meshgrid(az, el)
    a = np.abs(A)
    # lowest visible elevation: over the nose, down to the sides, rising again towards the tail
    floor = np.interp(a, [0, 20, 90, 135, 180], [-setup["over_nose"], -setup["over_nose"] - 3,
                                                 -setup["over_side"], -setup["over_side"] * 0.6, -5])
    visible = E >= floor
    behind = np.hypot((180 - a) / 1.0, (E - 5) / 0.9) < setup["rear_blind"]
    visible &= ~behind
    if setup["bow_frame"]:
        arch = 38 * np.sqrt(np.clip(1 - (a / 48.0) ** 2, 0, 1)) - 6
        visible &= ~((a < 48) & (np.abs(E - arch) < 3.5))
    return az, el, visible


def visible_share(az, el, visible):
    """Percent of all directions (weighted by solid angle) that can be seen."""
    w = np.cos(np.radians(el))[:, None] * np.ones((1, len(az) - 1))
    return float(100 * np.sum(w * visible[:, :-1]) / (np.sum(np.cos(np.radians(np.arange(-90, 91, 2)))) * (len(az) - 1)))


def _view_figure(setup, title):
    az, el, visible = visibility_grid(setup)
    fig = go.Figure(go.Heatmap(x=az, y=el, z=visible.astype(int), zmin=0, zmax=1, showscale=False,
                               colorscale=[[0, "#1f2937"], [1, "#38bdf8"]],
                               hovertemplate="azimuth %{x}°, elevation %{y}°<extra></extra>"))
    fig.add_hline(y=0, line_color="#ffffff", line_dash="dot", line_width=1)
    if setup["helmet_sight"]:
        phi = np.linspace(0, 2 * np.pi, 100)
        fig.add_trace(go.Scatter(x=80 * np.cos(phi), y=np.clip(55 * np.sin(phi), -60, 90), mode="lines",
                                 line=dict(color="#fbbf24", width=2, dash="dash"), hoverinfo="skip"))
    for x, label in ((0, "AHEAD"), (-90, "LEFT"), (90, "RIGHT"), (-172, "BEHIND")):
        fig.add_annotation(x=x, y=82, text=label, showarrow=False, font=dict(color="#0f172a", size=10),
                           xanchor="left" if x == -172 else "center", bgcolor="rgba(255,255,255,0.8)")
    fig.update_xaxes(title_text="azimuth (deg)", dtick=90, range=[-180, 180])
    fig.update_yaxes(title_text="elevation (deg)", dtick=30, range=[-60, 90])
    fig.update_layout(title_text=title)
    T.style_fig(fig, 330, False)
    fig.update_layout(hovermode="closest")
    return fig, visible_share(az, el, visible)


def render_dogfight(inp):
    T.hero("Within visual range", "Dogfight",
           "Cockpit visibility, combat features and turning performance, side by side.")
    T.callout("info", "<b>Simplified and illustrative.</b> Feature descriptions are general public knowledge and vary "
                      "by version. Viewing angles are assumptions (the F-16's 15° over the nose and 40° over the "
                      "side are widely quoted). No winner is predicted.")
    names = _pair("k_df")
    t1, t2, t3 = st.tabs(["Cockpit visibility", "Features", "Turning and energy"])
    setups, shares = [], []
    with t1:
        st.markdown("Blue = what the pilot can see, grey = blocked. Change the settings to design your own cockpit.")
        for column, name, side in zip(st.columns(2), names, ("Blue", "Red")):
            f = FEATURES[name]
            with column:
                st.markdown(f"**{side}: {AIRCRAFT[name].short}**")
                st.caption(f["canopy"])
                key = f"k_df_{side}_{name}"
                setup = dict(
                    bow_frame=not st.toggle("Frameless bubble (no bow frame)",
                                            key=_init(key + "_clear", not f["bow_frame"])),
                    helmet_sight=st.toggle("Helmet-mounted sight", key=_init(key + "_hms", f["helmet_sight"])),
                    over_nose=st.slider("View below horizon, ahead (deg)", 5, 25, key=_init(key + "_nose", f["over_nose"])),
                    over_side=st.slider("View below horizon, sides (deg)", 10, 60, key=_init(key + "_side", f["over_side"])),
                    rear_blind=st.slider("Blocked zone behind (deg)", 0, 60, key=_init(key + "_rear", f["rear_blind"])))
                fig, share = _view_figure(setup, f"{side}: {AIRCRAFT[name].short} view")
                T.show_fig(fig)
            setups.append(setup)
            shares.append(share)
        T.kpi_row([T.kpi(f"{side}: sky visible", f"{share:.0f}", "%", "of all directions, this simple model", tone)
                   for side, share, tone in zip(("Blue", "Red"), shares, ("accent", "bad"))])
        st.caption("Dashed yellow: the wider region where a helmet sight lets the pilot cue sensors by looking, "
                   "drawn schematically. Real pilots also turn their heads and roll the aircraft to see more.")
    yes = lambda v: "Yes" if v else "No"
    with t2:
        T.table([AIRCRAFT[n].short for n in names], [
            (label, [fn(FEATURES[n]) for n in names], None) for label, fn in (
                ("Forward bow frame", lambda f: yes(f["bow_frame"])),
                ("Helmet-mounted sight", lambda f: yes(f["helmet_sight"])),
                ("Thrust vectoring", lambda f: yes(f["vectoring"])),
                ("Built-in infrared search", lambda f: yes(f["irst"])),
                ("Gun", lambda f: f["gun"]),
                ("Flight controls", lambda f: f["controls"]))])
        for n in names:
            st.markdown(f"**{AIRCRAFT[n].short}:** {FEATURES[n]['canopy']} {FEATURES[n]['note']}")
        with st.expander("Why these matter"):
            st.markdown("""
- **Visibility:** a pilot who sees the opponent first, and keeps sight in a turn, can plan the next move.
- **Helmet sight:** points sensors where the pilot looks, away from the nose.
- **Thrust vectoring:** adds nose control at low speed. It is **not** included in the turn calculations.
- **Infrared search:** finds heat without sending out a radar signal.
""")
    with t3:
        altitude = st.slider("Altitude (m)", 0, 12000, step=250, key=_init("k_df_alt", 4000))
        data = []
        for n in names:
            ac = AIRCRAFT[n]
            mass = ac.ref_mass_kg
            values = {}
            for mode, label in ((SUSTAINED, "sus"), (MAXIMUM, "max")):
                v = _best(n, mass, altitude, mode, True)
                values[label] = turn_state(ac, mass, altitude, v, mode, True) if v else None
            values["tw"] = thrust_available(ac, altitude, True) / (mass * G0)
            values["wl"] = mass / ac.wing_area_m2
            data.append(values)

        def row(label, fn, fmt, high=True):
            v = [fn(d) for d in data]
            if any(x is None for x in v):
                return (label, ["–" if x is None else fmt.format(x) for x in v], None)
            best = None if abs(v[0] - v[1]) < 1e-9 else int(np.argmax(v) if high else np.argmin(v))
            return (label, [fmt.format(x) for x in v], best)

        T.table([AIRCRAFT[n].short for n in names], [
            row("Best sustained turn (°/s)", lambda d: d["sus"] and d["sus"]["rate"], "{:.1f}"),
            row("Best maximum turn (°/s)", lambda d: d["max"] and d["max"]["rate"], "{:.1f}"),
            row("Radius at maximum turn (m)", lambda d: d["max"] and d["max"]["radius"], "{:,.0f}", False),
            row("Thrust-to-weight (afterburner)", lambda d: d["tw"], "{:.2f}"),
            row("Wing loading (kg/m²)", lambda d: d["wl"], "{:.0f}", False),
        ])
        st.caption("Reference masses and illustrative thrust. Open Performance → Two-circle fight to see the turns.")
