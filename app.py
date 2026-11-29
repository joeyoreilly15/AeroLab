"""
AeroLab 8.0 - Aerodynamics Workbench
Run with:   python -m streamlit run app.py
"""
import streamlit as st

from data.aircraft import AIRCRAFT
from ui import theme as T
from ui.compare_airfoils import render_compare_airfoils
from ui.design_views import render_airfoil, render_cad, render_wing
from ui.fight_view import render_dogfight
from ui.missile_view import render_missiles
from ui.performance_views import render_performance, render_vn
from ui.supersonic_view import render_shock
from ui.views import (Inputs, render_about, render_airflow, render_compare,
                      render_level, render_overview, render_theory)

st.set_page_config(page_title="AeroLab", page_icon="✈️", layout="wide",
                   initial_sidebar_state="expanded")
T.inject_css()

# A page asked to open another one (for example CAD sending a sketch).
# This must run before the widgets are created.
for key, value in st.session_state.pop("pending", {}).items():
    st.session_state[key] = value
# The CAD tool is handed the saved sketch only when it is opened afresh.
if not (st.session_state.get("k_section") == "Design Lab"
        and st.session_state.get("k_page_d", "CAD Sketch") == "CAD Sketch"):
    st.session_state["cad_initial"] = st.session_state.get("cad_project")

# Keep widget choices when their page is not on screen.
for key in list(st.session_state):
    if str(key).startswith("k_"):
        st.session_state[key] = st.session_state[key]


def render_reference(inp):
    theory, about = st.tabs(["Theory", "Assumptions & about"])
    with theory:
        render_theory(inp)
    with about:
        render_about(inp)


AIRCRAFT_PAGES = {
    "Overview": render_overview, "Level Flight": render_level, "Performance": render_performance,
    "V-n Diagram": render_vn, "Airflow 3D": render_airflow, "Compare": render_compare,
    "Dogfight": render_dogfight, "Missiles": render_missiles,
}
DESIGN_PAGES = {"CAD Sketch": render_cad, "Airfoil 2D": render_airfoil, "Airfoil Compare": render_compare_airfoils,
                "Wing 3D": render_wing, "Shockwaves": render_shock}

# Which sidebar controls each aircraft page uses
USES = {
    "Overview": {"speed", "alt", "aoa", "area"},
    "Level Flight": {"speed", "alt", "area", "mass", "bank"},
    "Performance": {"speed", "alt", "area", "mass"},
    "V-n Diagram": {"speed", "alt", "area", "mass", "bank"},
    "Airflow 3D": {"speed", "alt", "aoa", "area"},
    "Compare": {"speed", "alt", "aoa", "bank"},
}


def slider(label, low, high, default, step, key, **kw):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.slider(label, low, high, step=step, key=key, **kw)


with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">A</div><div class="name">AEROLAB</div></div>'
                '<div class="brand-sub">AERODYNAMICS WORKBENCH</div>', unsafe_allow_html=True)
    section = st.selectbox("Section", ["Aircraft", "Design Lab", "Reference"], key="k_section")
    if section == "Aircraft":
        page = st.radio("Aircraft page", list(AIRCRAFT_PAGES), label_visibility="collapsed", key="k_page_a")
    elif section == "Design Lab":
        page = st.radio("Design page", list(DESIGN_PAGES), label_visibility="collapsed", key="k_page_d")
    else:
        page = None

    inputs = None
    if section != "Design Lab" and page not in ("Dogfight", "Missiles"):    # these pick their own
        st.divider()
        name = st.selectbox("Aircraft", list(AIRCRAFT), key="k_aircraft")
        ac = AIRCRAFT[name]
        use = USES.get(page, set())
        airspeed, altitude, alpha, bank = 200, 3000, 5.0, 0
        area, mass = float(ac.wing_area_m2), int(ac.ref_mass_kg)
        if "speed" in use:
            airspeed = slider("Airspeed (m/s)", 60, 350, 200, 5, "k_speed")
        if "alt" in use:
            altitude = slider("Altitude (m)", 0, 15000, 3000, 250, "k_alt")
        if "aoa" in use:
            alpha = slider("Angle of attack (deg)", -5.0, 30.0, 5.0, 0.5, "k_alpha")
        if "bank" in use:
            bank = slider("Bank angle (deg)", 0, 70, 0, 5, "k_bank")
        if use & {"area", "mass"}:
            with st.expander("Aircraft setup"):
                if "area" in use:
                    area = slider("Wing area (m²)", 10.0, 100.0, area, 0.1, f"k_wing_{name}")
                if "mass" in use:
                    mass = slider("Mass (kg)", 5000, 40000, mass, 250, f"k_mass_{name}")
        inputs = Inputs(ac=ac, airspeed=float(airspeed), altitude=float(altitude), alpha=float(alpha),
                        wing_area=float(area), mass=float(mass), bank=float(bank))
    st.caption("Educational model · v8.0")

if section == "Aircraft":
    AIRCRAFT_PAGES[page](inputs)
elif section == "Design Lab":
    DESIGN_PAGES[page]()
else:
    render_reference(inputs)
