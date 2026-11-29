"""AeroLab - missile library with an airflow viewer."""
from pathlib import Path

import streamlit as st

from ui import theme as T

VIEWER = Path(__file__).resolve().parents[1] / "core" / "missile_viewer" / "viewer.html"
HEIGHT = 712


def show_missile_viewer():
    T.show_html(VIEWER.read_text(encoding="utf-8"), HEIGHT)
    st.caption("Drag a missile onto the 3D view. Drag the view to rotate, scroll to zoom, and change the angle of attack.")
    T.callout("info", "<b>Illustrative only.</b> Shapes are simplified sketches of publicly known layouts, not to "
                      "scale with each other. The airflow is a simple low-speed picture: real missiles fly mostly "
                      "supersonic, with shock waves. No performance values are calculated.")


def render_missiles(inp=None):
    T.hero("Aircraft", "Missiles", "Compare air-to-air missile layouts and watch the airflow around them.")
    show_missile_viewer()
