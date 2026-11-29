"""
AeroLab - inverse airfoil design: find the shape that gives a wanted pressure curve

The airfoil is described by CST (class-shape transformation) polynomials,

    y(x) = sqrt(x) (1 - x) * sum_i A_i * Bernstein_i(x)       (one set per surface)

and the coefficients are adjusted with a damped least-squares (Levenberg-
Marquardt) search until the panel-method pressures match the target. The flow
is inviscid and incompressible. Not every pressure curve belongs to a real
airfoil, so the result reports how close it got.
"""
from math import comb

import numpy as np

from core.airfoil import surfaces
from core.panel2d import PanelSolver

ORDER = 7                                   # 8 coefficients per surface
STATIONS = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 36)))[2:-2]


def _basis(x):
    x = np.asarray(x, dtype=float)
    cls = np.sqrt(x) * (1 - x)
    return np.stack([cls * comb(ORDER, i) * x**i * (1 - x)**(ORDER - i) for i in range(ORDER + 1)], axis=1)


def cst_fit(pts):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 121)))[1:-1]
    _, upper, lower = surfaces(pts, x)
    B = _basis(x)
    return np.r_[np.linalg.lstsq(B, upper, rcond=None)[0], np.linalg.lstsq(B, lower, rcond=None)[0]]


def cst_shape(coeffs, per_side=81):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, per_side)))
    B = _basis(x)
    upper, lower = B @ coeffs[:ORDER + 1], B @ coeffs[ORDER + 1:]
    return np.vstack([np.column_stack([x, upper])[::-1], np.column_stack([x, lower])[1:]])


def pressure_at_stations(pts, alpha):
    """(cp_upper, cp_lower) at the fixed chordwise stations."""
    sol = PanelSolver(pts).solve(alpha)
    mid, cp = sol["mid"], sol["cp"]
    i = int(np.argmin(mid[:, 0]))
    low_x, low_cp = mid[:i + 1, 0][::-1], cp[:i + 1][::-1]
    return (np.interp(STATIONS, mid[i:, 0], cp[i:]), np.interp(STATIONS, low_x, low_cp))


def _valid(coeffs):
    x = np.linspace(0.02, 0.98, 60)
    B = _basis(x)
    gap = B @ coeffs[:ORDER + 1] - B @ coeffs[ORDER + 1:]
    return bool(np.all(gap > 0.004 * np.sqrt(x) * (1 - x)) and gap.max() < 0.5)


def design(pts, alpha, target_upper, target_lower, iterations=30) -> dict:
    """Modify the airfoil pts until its pressures at angle alpha match the targets."""
    target = np.r_[target_upper, target_lower]
    if target.shape != (2 * len(STATIONS),) or not np.isfinite(target).all():
        raise ValueError("The target pressure curve is incomplete.")
    coeffs = cst_fit(pts)
    if not _valid(coeffs):
        raise ValueError("The starting airfoil is too thin or irregular for inverse design.")
    start = coeffs.copy()

    def residual(c):
        r = np.concatenate(pressure_at_stations(cst_shape(c), alpha)) - target
        return np.r_[r, 0.02 * (c - start)]       # gentle pull towards the start

    r = residual(coeffs)
    damping = 1e-2
    for _ in range(iterations):
        J = np.empty((len(r), len(coeffs)))
        for k in range(len(coeffs)):
            step = coeffs.copy()
            step[k] += 1e-5
            J[:, k] = (residual(step) - r) / 1e-5
        improved = False
        while damping < 1e5:
            A = J.T @ J
            delta = np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-9), -J.T @ r)
            trial = coeffs + delta
            if _valid(trial):
                r_trial = residual(trial)
                if r_trial @ r_trial < r @ r:
                    gain = 1 - (r_trial @ r_trial) / (r @ r)
                    coeffs, r, damping, improved = trial, r_trial, damping / 3, True
                    break
            damping *= 4
        if not improved or gain < 1e-4:
            break
    shape = cst_shape(coeffs)
    upper, lower = pressure_at_stations(shape, alpha)
    error = np.r_[upper, lower] - target
    return dict(points=shape, cp_upper=upper, cp_lower=lower,
                rms=float(np.sqrt(np.mean(error**2))), worst=float(np.abs(error).max()))
