"""
AeroLab - 2D airfoil analysis (panel method + boundary layer + corrections)

1. Inviscid flow: Hess-Smith panel method.
2. Boundary layers on both surfaces from the inviscid edge speed (one-way: the
   boundary layer does not change the pressure field).
3. Viscous lift loss: a constant efficiency VISCOUS_LIFT (boundary layers
   de-camber a real section) times the Kirchhoff separation factor
   ((1 + sqrt(f)) / 2)^2, f = separation position on the suction side.
   VISCOUS_LIFT and the separation shape factor are EMPIRICAL values calibrated
   on published NACA 0012 data. Other sections are predictions, not fits.
4. Compressibility: Karman-Tsien correction of the pressure coefficient.

This is a fast engineering estimate in the spirit of XFOIL / XFLR5, but simpler:
it is not viscous-inviscid coupled and it is not CFD.
"""
import numpy as np

from core.boundary_layer import march, squire_young
from core.panel2d import PanelSolver

GAMMA = 1.4
VISCOUS_LIFT = 0.92


def karman_tsien(cp, mach):
    if mach <= 0:
        return cp
    beta = np.sqrt(1 - mach**2)
    den = beta + mach**2 / (1 + beta) * np.asarray(cp) / 2
    return cp / np.maximum(den, 0.05)


def critical_cp(mach, gamma=GAMMA):
    if mach <= 0 or gamma is None:
        return -np.inf
    ratio = (2 + (gamma - 1) * mach**2) / (gamma + 1)
    return 2 / (gamma * mach**2) * (ratio ** (gamma / (gamma - 1)) - 1)


def _split(sol):
    """Upper and lower surfaces as (s, ue, x), each starting at the stagnation point."""
    vt, mid, length = sol["vt"], sol["mid"], sol["length"]
    s = np.cumsum(length) - length / 2
    change = np.where((vt[:-1] < 0) & (vt[1:] >= 0))[0]
    if len(change):
        i = change[np.argmin(mid[change, 0])]
    else:
        i = int(np.argmin(np.abs(vt)))
    frac = -vt[i] / (vt[i + 1] - vt[i]) if vt[i + 1] != vt[i] else 0.5
    s0 = s[i] + frac * (s[i + 1] - s[i])
    up = slice(i + 1, None)
    lo = slice(i, None, -1)
    out = []
    for part, sign in ((up, 1), (lo, -1)):
        sd = np.abs(s[part] - s0)
        ue, x = sign * vt[part], mid[part, 0]
        keep = sd > 1e-5
        out.append((sd[keep], ue[keep], x[keep]))
    return out


def analyse(solver: PanelSolver, alpha, re, mach=0.0, x_trip_upper=1.0, x_trip_lower=1.0,
            gamma=GAMMA) -> dict:
    inv = solver.solve(alpha)
    upper, lower = (march(*side, re, trip) for side, trip in
                    zip(_split(inv), (x_trip_upper, x_trip_lower)))
    cp = karman_tsien(inv["cp"], mach)
    comp = solver.forces(cp, alpha)
    suction = upper if comp["cl"] >= 0 else lower
    f = float(np.clip(suction["x_separation"], 0, 1))
    f_eff = min(f / 0.97, 1.0)                    # separation in the last 3% is ignored
    factor = ((1 + np.sqrt(f_eff)) / 2) ** 2
    cl = comp["cl"] * factor * VISCOUS_LIFT
    cd = squire_young(upper) + squire_young(lower)
    warnings = []
    if f < 0.85:
        warnings.append("Large separated region: stalled or near stall, results are unreliable.")
    if inv["cp"].min() < 0 and cp.min() < critical_cp(mach, gamma):
        warnings.append("Local flow is supersonic. Shocks are not modeled.")
    if re < 2e5:
        warnings.append("Low Reynolds number: separation bubbles are poorly modeled.")
    return dict(alpha=float(alpha), re=float(re), mach=float(mach), cl=float(cl), cd=float(cd),
                cm=float(comp["cm"] * VISCOUS_LIFT), l_over_d=float(cl / cd) if cd > 0 else float("nan"),
                cl_inviscid=float(inv["cl"]), cp=cp, mid=inv["mid"], inviscid=inv,
                upper=upper, lower=lower, x_tr_upper=upper["x_transition"],
                x_tr_lower=lower["x_transition"], x_sep=f, cp_crit=critical_cp(mach, gamma),
                warnings=warnings)


def polar(pts, alphas, re, mach=0.0, x_trip_upper=1.0, x_trip_lower=1.0) -> dict:
    solver = PanelSolver(pts)
    keys = ("alpha", "cl", "cd", "cm", "l_over_d", "x_tr_upper", "x_tr_lower", "x_sep", "cl_inviscid")
    rows = [analyse(solver, a, re, mach, x_trip_upper, x_trip_lower) for a in alphas]
    return {k: np.array([r[k] for r in rows]) for k in keys}


def inside_outline(points, outline):
    """Boolean mask: which points lie inside a closed outline (ray casting)."""
    x, y = points[:, 0, None], points[:, 1, None]
    a, b = outline, np.roll(outline, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    dy = np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / dy
    return np.sum(crosses & (x < xi), axis=1) % 2 == 1


def flow_field(pts, alpha, nx=120, ny=75, seeds=21):
    """Inviscid speed map and streamlines in WIND axes: the free stream is
    horizontal and the airfoil is pitched nose-up by alpha about quarter chord.

    Returns x, y, speed (ny, nx), paths (steps, seeds, 2) and the rotated outline.
    """
    solver = PanelSolver(pts)
    sol = solver.solve(alpha)
    a = np.radians(alpha)
    pivot = np.array([0.25, 0.0])
    to_wind = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

    def wind(p):
        return (p - pivot) @ to_wind.T + pivot

    def body(p):
        return (p - pivot) @ to_wind + pivot

    x, y = np.linspace(-0.6, 1.5, nx), np.linspace(-0.6, 0.6, ny)
    grid = body(np.array([(i, j) for j in y for i in x]))
    u, v = solver.velocity(sol, grid)
    speed = np.hypot(u, v)
    speed[inside_outline(grid, pts)] = np.nan

    p = body(np.column_stack([np.full(seeds, -0.6), np.linspace(-0.55, 0.55, seeds) - 0.03]))
    path, h = [wind(p)], 0.015
    for _ in range(200):
        u, v = solver.velocity(sol, p)
        d = np.column_stack([u, v]) / np.maximum(np.hypot(u, v), 1e-6)[:, None]
        u, v = solver.velocity(sol, p + 0.5 * h * d)
        d = np.column_stack([u, v]) / np.maximum(np.hypot(u, v), 1e-6)[:, None]
        p = p + h * d
        p[(wind(p)[:, 0] > 1.5) | inside_outline(p, pts)] = np.nan
        path.append(wind(p))
    return x, y, speed.reshape(ny, nx), np.array(path), wind(np.asarray(pts))
