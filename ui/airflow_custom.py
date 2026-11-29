"""AeroLab - Airflow 3D for the user's own model (uploaded or sent from CAD)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.mesh3d import AXES, SourcePanels3D, load_mesh, prepare, rotate_to_wind
from ui import theme as T


@st.cache_data(show_spinner="Meshing the model and solving the flow…", max_entries=12)
def _solve(data, name, forward, up, alpha):
    panels, info = prepare(load_mesh(name, data), forward, up)
    solver = SourcePanels3D(panels, alpha)
    paths, speeds = solver.streamlines()
    return panels, info, solver.surface_cp(), paths, speeds


def _figure(panels, cp, paths, speeds, alpha, show_lines):
    corners = rotate_to_wind(panels.reshape(-1, 3), alpha)
    ids = np.arange(len(corners)).reshape(-1, 3)
    # plotting axes: x downstream, y span, z up
    fig = go.Figure(go.Mesh3d(
        x=corners[:, 0], y=corners[:, 2], z=corners[:, 1], i=ids[:, 0], j=ids[:, 1], k=ids[:, 2],
        intensity=cp, intensitymode="cell", colorscale="RdBu_r", cmin=-1.5, cmax=1.0, flatshading=True,
        colorbar=dict(title=dict(text="Cp"), len=0.6, x=1.0), name="Surface", hovertemplate="Cp %{intensity:.2f}<extra></extra>"))
    if show_lines:
        xs, ys, zs, colour = [], [], [], []
        for k in range(paths.shape[1]):
            line = rotate_to_wind(paths[:, k, :], alpha)
            xs += [*line[:, 0], np.nan]
            ys += [*line[:, 2], np.nan]
            zs += [*line[:, 1], np.nan]
            colour += [*np.nan_to_num(speeds[:, k], nan=1.0), 1.0]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", hoverinfo="skip", name="Streamlines",
                                   line=dict(color=colour, colorscale="Turbo", cmin=0.5, cmax=1.5, width=3)))
    hidden = dict(visible=False)
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#0a1222", showlegend=False,
                      font=dict(color="#e6edf7"), uirevision="design",
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data", bgcolor="#0a1222",
                                 camera=dict(eye=dict(x=-1.0, y=-1.25, z=0.65))))
    return fig


def render_custom_flow(inp):
    upload = st.file_uploader("Upload your model (.stl or .obj, up to 8 MB). Drag it onto this box.",
                              type=["stl", "obj"], key="design_upload")
    if upload is not None and st.session_state.get("design_upload_id") != upload.file_id:
        st.session_state["design_upload_id"] = upload.file_id
        st.session_state["design_mesh"] = (upload.name, upload.getvalue())
    if "design_mesh" not in st.session_state:
        T.callout("info", "Upload a file, or open <b>Design Lab → CAD Sketch</b> and send your part here.")
        return
    name, data = st.session_state["design_mesh"]
    st.caption(f"Current model: {name}")
    for key, value in (("k_fwd", "-X"), ("k_up", "+Y")):
        if key not in st.session_state:
            st.session_state[key] = value
    c1, c2, c3 = st.columns(3)
    forward = c1.selectbox("Nose / leading edge points toward", list(AXES), key="k_fwd")
    up = c2.selectbox("Up direction in your file", list(AXES), key="k_up")
    show_lines = c3.toggle("Streamlines", value=True)
    try:
        panels, info, cp, paths, speeds = _solve(data, name, forward, up, inp.alpha)
    except (ValueError, np.linalg.LinAlgError) as err:
        st.error(f"Could not analyse this model: {err}")
        return
    if not info["closed"]:
        T.callout("bad", "<b>This mesh is not watertight</b> (it has holes or flipped faces). "
                         "The colours and streamlines may be wrong. Repair it in your CAD tool.")
    if info["reduced"]:
        T.callout("info", f"Your model had {info['input_faces']:,} triangles and was simplified for speed. "
                          "Small details may be lost.")
    if abs(inp.alpha) > 0.1:
        T.callout("warn", "<b>No lift is modeled here.</b> At an angle of attack the flow wraps around sharp "
                          "trailing edges, which real air does not do. Treat edge colours with caution.")
    q = 0.5 * T.air_density(inp.altitude) * inp.airspeed**2
    low = float(np.percentile(cp, 2))
    T.kpi_row([
        T.kpi("Angle of attack", f"{inp.alpha:.1f}", "°", "set in the sidebar", "accent"),
        T.kpi("Lowest Cp", f"{low:.2f}", "", "2nd percentile of panels", "ok"),
        T.kpi("Dynamic pressure", f"{q / 1000:.2f}", "kPa", f"at {inp.airspeed:.0f} m/s", "violet"),
        T.kpi("Panels", f"{info['panels']:,}", "", "used in the solution"),
    ])
    st.plotly_chart(_figure(panels, cp, paths, speeds, inp.alpha, show_lines), theme=None,
                    config={"displaylogo": False, "responsive": True})
    st.caption("Drag to rotate, scroll to zoom. Surface: blue = suction (faster air), red = higher pressure. "
               "Line colour: local speed. Wind blows along the long axis from the nose.")
    T.callout("info", "<b>What this is:</b> a 3D source panel method (incompressible, inviscid, no wake). "
                      "It shows how air moves around your shape. It does <b>not</b> predict lift, drag, "
                      "separation or stall. For wing lift and drag use <b>Design Lab → Wing 3D</b>.")
