# AeroLab 8.0

Interactive aerodynamics workbench (educational).

## Run it
Open a terminal in this folder (the one containing `app.py`):
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The Airflow 3D page loads Three.js from the internet.

## Test it
```
python -m unittest -v
```

## Pages
**Aircraft** - Overview, Level Flight, Performance, V-n Diagram, Airflow 3D, Compare
(Airflow 3D also accepts your own .stl or .obj model)
Performance includes a two-circle turn fight with fuel and flight time, shown from above or as
3D turn cylinders (Tacview style) with telemetry, range and angle-off between the two aircraft.
Dogfight (visibility, features, turning) and Missiles (shapes and airflow) are below Compare.
**Design Lab**
- Airfoil Compare: two airfoils side by side
- CAD Sketch: dimension pop-ups, splines, polylines, NACA 4-digit generator, extrude, drag to analysis, STL / .dat export
- Airfoil 2D: fluid selection (Reynolds and Mach calculated), automatic Cl/Cd/Cm charts,
  inverse design from an edited pressure curve, pressure, flow field, boundary layer, .dat, CSV
- Wing 3D: vortex lattice, spanwise loading, induced and profile drag, wing polars
- Shockwaves: schlieren, pressure, Mach and temperature pictures for diamond, biconvex and
  flat-plate airfoils from Mach 1.3 to 5, blunt-nose bow shock, Cl/Cd/Cm charts

**Reference** - equations and assumptions

## Layout
```
app.py                  entry point and navigation
core/aero.py, flight.py, performance.py   aircraft physics
core/airfoil.py         NACA 4-digit, .dat files, splines
core/panel2d.py         2D panel method
core/boundary_layer.py  laminar, transition, turbulent
core/analysis2d.py      combines them, corrections, flow field
core/vlm.py             3D vortex lattice
core/cad.py, cad_component/  sketch and extrude tool
core/fluids.py          fluid properties, Reynolds number
core/inverse.py, cp_component/   inverse design
core/supersonic.py      shocks, expansions, bow shock
core/turnfight.py, turncircles.py, wing_geometry.py, missile_viewer/
core/mesh3d.py          model upload and 3D panel method
core/airflow.py         3D airflow viewer
data/                   aircraft numbers and 3D shapes
ui/                     pages and theme (turn3d_view.py = 3D turn circles)
tests/                  physics checks
```

## Honesty notes
- Wing areas are approximate public values. Masses, thrust, g limits and aircraft
  coefficients are illustrative.
- 3D aircraft shapes are simplified and affect only the picture.
- This is not CFD. The airfoil solver is not viscous-inviscid coupled. Two lift
  corrections are empirical, calibrated on NACA 0012. Maximum lift can be off by
  25% or more for some sections. See "How accurate is it?" on the Airfoil 2D page.
