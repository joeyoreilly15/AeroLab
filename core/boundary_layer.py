"""
AeroLab - integral boundary-layer solver (incompressible, one-way coupled)

Laminar     : Thwaites' method
Transition  : Michel's criterion, laminar separation (short bubble), or a forced trip
Turbulent   : Head's entrainment method (the turbulence closure), with the
              Ludwieg-Tillmann skin-friction law
Drag        : Squire-Young formula applied near the trailing edge

Lengths are in chords, speeds in free-stream speeds, so viscosity = 1 / Re.
"""
import numpy as np

# Calibrated on NACA 0012 maximum lift at Re = 6 million (see core/analysis2d.py).
H_SEPARATION = 1.85


def _thwaites_H_l(lam):
    lam = float(np.clip(lam, -0.09, 0.25))
    if lam >= 0:
        return 2.61 - 3.75 * lam + 5.24 * lam**2, 0.22 + 1.57 * lam - 1.8 * lam**2
    return (2.088 + 0.0731 / (lam + 0.14),
            0.22 + 1.402 * lam + 0.018 * lam / (lam + 0.107))


def _H1_of_H(H):
    H = max(H, 1.11)
    if H <= 1.6:
        return 3.3 + 0.8234 * (H - 1.1) ** -1.287
    return 3.3 + 1.5501 * (H - 0.6778) ** -3.064


def _H_of_H1(H1):
    H1 = max(H1, 3.32)
    if H1 >= 5.3:
        return 1.1 + 0.86 * (H1 - 3.3) ** -0.777
    return 0.6778 + 1.1538 * (H1 - 3.3) ** -0.326


def cf_ludwieg_tillmann(H, re_theta):
    return 0.246 * 10 ** (-0.678 * H) * max(re_theta, 50.0) ** -0.268


def march(s, ue, x, re, x_trip=1.0) -> dict:
    """March one surface from the stagnation point to the trailing edge.

    s: arc length from stagnation (increasing), ue: edge speed (>0), x: chordwise
    position, re: chord Reynolds number, x_trip: forced transition position.
    """
    nu = 1.0 / re
    n = len(s)
    theta, H, cf = np.zeros(n), np.full(n, 2.6), np.zeros(n)
    ue = np.maximum(np.asarray(ue, dtype=float), 1e-4)
    due = np.gradient(ue, s)
    integral = 0.0
    i_tr, how = None, "none"
    slope0 = max(ue[0] / max(s[0], 1e-6), 1e-3)
    for i in range(n):
        if i == 0:
            theta[i] = np.sqrt(0.075 * nu / slope0)
            integral = theta[i]**2 * ue[i]**6 / (0.45 * nu)
        else:
            integral += 0.5 * (ue[i]**5 + ue[i - 1]**5) * (s[i] - s[i - 1])
            theta[i] = np.sqrt(0.45 * nu * integral / ue[i]**6)
        lam = theta[i]**2 * due[i] / nu
        H[i], ell = _thwaites_H_l(lam)
        cf[i] = 2 * nu * ell / (ue[i] * theta[i])
        re_s = ue[i] * s[i] * re
        re_th = ue[i] * theta[i] * re
        if x[i] >= x_trip and i > 0:
            i_tr, how = i, "forced"
        elif re_s > 1e4 and re_th > 1.174 * (1 + 22400 / re_s) * re_s**0.46:
            i_tr, how = i, "natural"
        elif lam < -0.09 and x[i] > 0.005:
            i_tr, how = i, "bubble"
        if i_tr is not None:
            break

    i_sep = None
    if i_tr is not None:
        th = theta[i_tr]
        h = 1.4
        flux = ue[i_tr] * th * _H1_of_H(h)            # entrainment variable Ue*theta*H1
        H[i_tr] = h
        cf[i_tr] = cf_ludwieg_tillmann(h, ue[i_tr] * th * re)
        for i in range(i_tr + 1, n):
            ds = s[i] - s[i - 1]
            sub = max(4, int(ds / max(th, 1e-6) / 2) + 1)
            sub = min(sub, 60)
            for k in range(sub):
                f = (k + 0.5) / sub
                u = ue[i - 1] + f * (ue[i] - ue[i - 1])
                dudx = (ue[i] - ue[i - 1]) / max(ds, 1e-9)
                separated = i_sep is not None
                c_f = 0.0 if separated else cf_ludwieg_tillmann(h, u * th * re)
                dth = c_f / 2 - (h + 2) * th / u * dudx
                th = max(th + dth * ds / sub, 1e-7)
                H1 = flux / (u * th)
                flux += u * 0.0306 * max(H1 - 3.0, 0.05) ** -0.6169 * ds / sub
                if not separated:
                    h = _H_of_H1(flux / (u * th))
                    if h >= H_SEPARATION:
                        h, i_sep = H_SEPARATION, i
            theta[i], H[i] = th, h
            cf[i] = 0.0 if i_sep is not None else cf_ludwieg_tillmann(h, ue[i] * th * re)

    return dict(s=s, x=x, ue=ue, theta=theta, H=H, cf=cf, delta_star=H * theta,
                x_transition=float(x[i_tr]) if i_tr is not None else 1.0, transition=how,
                x_separation=float(x[i_sep]) if i_sep is not None else 1.0)


def squire_young(side, x_eval=0.97) -> float:
    """Profile drag contribution of one surface, evaluated just ahead of the TE
    (the inviscid edge speed is unrealistic at the trailing edge itself)."""
    idx = np.where(side["x"] <= x_eval)[0]
    i = int(idx[-1]) if len(idx) else len(side["x"]) - 1
    H = min(side["H"][i], H_SEPARATION)
    return float(2 * side["theta"][i] * side["ue"][i] ** ((H + 5) / 2))
