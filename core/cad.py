"""
AeroLab CAD - a small sketch-and-extrude tool that runs in the browser.

core/cad_component/index.html is a Streamlit component with no external
libraries. It can send the current sketch back to Python, so a design goes
straight to the analysis pages without saving a file.
"""
from pathlib import Path

COMPONENT_DIR = Path(__file__).with_name("cad_component")


def build_cad_html() -> str:
    """The page source (used by the tests)."""
    return (COMPONENT_DIR / "index.html").read_text(encoding="utf-8")
