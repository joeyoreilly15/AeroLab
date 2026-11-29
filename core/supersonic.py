"""
AeroLab - supersonic flow: shock waves and expansion fans

Oblique shocks (theta-beta-Mach), Prandtl-Meyer expansions and shock-expansion
theory for sharp airfoils; Billig's correlation for the bow shock of a blunt nose.
Two-dimensional, inviscid, steady, calorically perfect gas.

Limits: shocks and expansions are not allowed to interact (waves far from the
airfoil are approximate) and sharp-airfoil results need attached shocks.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SHAPES = ["Diamond wedge", "Biconvex", "Flat plate"]


class Detached(ValueError):
    """The shock cannot stay attached (or the flow behind it is subsonic)."""


@dataclass(frozen=True)
class State:
    mach: float
    p: float          # pressure / free-stream pressure
    rho: float        # density / free-stream density
    theta: float      # flow direction, radians

    @property
    def temperature(self):
        return self.p / self.rho


# ------------------------------------------------------------------ relations
def normal_shock(mach, g=1.4):
    """Downstream Mach, pressure ratio, density ratio."""
    m2 = np.sqrt((1 + 0.5 * (g - 1) * mach**2) / (g * mach**2 - 0.5 * (g - 1)))
    p = 1 + 2 * g / (g + 1) * (mach**2 - 1)
    rho = (g + 1) * mach**2 / ((g - 1) * mach**2 + 2)
    return float(m2), float(p), float(rho)


def deflection(beta, mach, g=1.4):
    """Flow turning angle produced by a shock at wave angle beta (radians)."""
    s = mach**2 * np.sin(beta)**2 - 1
    return np.arctan(2 / np.tan(beta) * s / (mach**2 * (g + np.cos(2 * beta)) + 2))


def max_deflection(mach, g=1.4):
    """(largest attached turning angle, its wave angle), radians."""
    m2 = mach**2
    root = np.sqrt((g + 1) * ((g + 1) * m2**2 / 16 + (g - 1) * m2 / 2 + 1))
    beta = np.arcsin(np.sqrt(np.clip(((g + 1) * m2 / 4 - 1 + root) / (g * m2), 0, 1)))
    return float(deflection(beta, mach, g)), float(beta)


def shock_angle(mach, theta, g=1.4):
    """Weak-shock wave angle for turning angle theta (radians)."""
    if mach <= 1:
        raise Detached("The local flow is not supersonic.")
    limit, beta_max = max_deflection(mach, g)
    if theta > limit:
        raise Detached(f"A {np.degrees(theta):.1f}° turn is more than the {np.degrees(limit):.1f}° "
                       f"an attached shock can make at Mach {mach:.2f}.")
    lo, hi = np.arcsin(1 / mach), beta_max
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if deflection(mid, mach, g) < theta else (lo, mid)
    return float(0.5 * (lo + hi))


def prandtl_meyer(mach, g=1.4):
    k = np.sqrt((g + 1) / (g - 1))
    b = np.sqrt(np.maximum(np.asarray(mach, dtype=float)**2 - 1, 0))
    return k * np.arctan(b / k) - np.arctan(b)


@lru_cache(maxsize=8)
def _nu_table(g):
    mach = 1 + np.concatenate([[0], np.logspace(-6, np.log10(199), 20000)])
    return prandtl_meyer(mach, g), mach


def mach_from_nu(nu, g=1.4):
    """Mach number(s) for a Prandtl-Meyer angle."""
    table_nu, table_mach = _nu_table(g)
    if np.max(nu) >= table_nu[-1]:
        raise Detached("The expansion is larger than a gas can make.")
    mach = np.interp(nu, table_nu, table_mach)
    return float(mach) if np.ndim(mach) == 0 else mach


def turn(state: State, target, g=1.4, detail=True):
    """
    Turn the flow above a surface to direction `target`.
    Returns (kind, [(ray angle, state after the ray), ...]).
    """
    delta = target - state.theta
    if abs(delta) < 1e-7:
        return None, []
    if delta > 0:                                          # compression: oblique shock
        beta = shock_angle(state.mach, delta, g)
        mn2, p, rho = normal_shock(state.mach * np.sin(beta), g)
        m2 = mn2 / np.sin(beta - delta)
        if m2 <= 1.0:
            raise Detached("The flow behind the shock is subsonic, which this method cannot continue.")
        return "shock", [(state.theta + beta, State(float(m2), state.p * p, state.rho * rho, target))]
    if state.mach <= 1:
        raise Detached("The local flow is not supersonic.")
    nu1 = prandtl_meyer(state.mach, g)                     # expansion fan
    count = int(np.ceil(np.degrees(-delta) / 0.25)) + 1 if detail else 2
    rays = []
    fractions = np.linspace(0, 1, count)
    for f, m in zip(fractions, mach_from_nu(nu1 - fractions * delta, g)):
        m = state.mach if f == 0 else float(m)
        t_ratio = (1 + 0.5 * (g - 1) * state.mach**2) / (1 + 0.5 * (g - 1) * m**2)
        s = State(m, state.p * t_ratio ** (g / (g - 1)), state.rho * t_ratio ** (1 / (g - 1)),
                  state.theta + f * delta)
        rays.append((s.theta + np.arcsin(1 / m), s))
    return "fan", rays


# ------------------------------------------------------------------ airfoils
def section(shape, thickness=0.06, position=0.5):
    """(upper, lower) vertex arrays from leading to trailing edge, chord 1."""
    if shape == "Flat plate":
        upper = np.array([[0.0, 0.0], [1.0, 0.0]])
        return upper, upper.copy()
    if shape == "Diamond wedge":
        upper = np.array([[0.0, 0.0], [position, thickness / 2], [1.0, 0.0]])
    elif shape == "Biconvex":
        x = np.linspace(0, 1, 25)
        upper = np.column_stack([x, 2 * thickness * x * (1 - x)])
    else:
        raise ValueError(f"Unknown shape: {shape}")
    return upper, upper * [1, -1]


def _rotate(pts, alpha):
    """Pitch about mid-chord so the free stream stays horizontal."""
    c, s = np.cos(alpha), np.sin(alpha)
    d = pts - [0.5, 0]
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]) + [0.5, 0]


def _march(body, mach, g):
    """Flow along the top side of a body (vertices in wind axes)."""
    state = State(mach, 1.0, 1.0, 0.0)
    waves, states = [], []
    for a, b in zip(body[:-1], body[1:]):
        kind, rays = turn(state, float(np.arctan2(*(b - a)[::-1])), g)
        if rays:
            waves.append(dict(kind=kind, origin=a, rays=rays))
            state = rays[-1][1]
        states.append(state)
    return waves, states


def solve_airfoil(shape, mach, alpha_deg, thickness=0.06, position=0.5, g=1.4) -> dict:
    if mach <= 1.05:
        raise ValueError("The supersonic solver needs Mach above 1.05.")
    alpha = np.radians(alpha_deg)
    upper, lower = section(shape, thickness, position)
    up = _rotate(upper, alpha)
    low = _rotate(lower, alpha) * [1, -1]                   # mirrored: treated as a top side
    sides = {}
    for name, body in (("upper", up), ("lower", low)):
        waves, states = _march(body, float(mach), g)
        sides[name] = dict(body=body, waves=waves, states=states)

    # trailing edge: both sides leave along one slip line with equal pressure
    last_u, last_l = sides["upper"]["states"][-1], sides["lower"]["states"][-1]

    def pressure_after(state, target):
        try:
            rays = turn(state, target, g, detail=False)[1]
        except Detached:                       # too strong a turn counts as very high pressure
            return np.inf if target > state.theta else 0.0
        return rays[-1][1].p if rays else state.p

    lo, hi = -0.25, 0.25                        # the slip line stays close to the free stream
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        too_far = pressure_after(last_u, mid) > pressure_after(last_l, -mid)
        lo, hi = (lo, mid) if too_far else (mid, hi)
    slip = 0.5 * (lo + hi)
    for name, target in (("upper", slip), ("lower", -slip)):
        side = sides[name]
        kind, rays = turn(side["states"][-1], target, g)
        if rays:
            side["waves"].append(dict(kind=kind, origin=side["body"][-1], rays=rays))

    # pressure forces
    q = 0.5 * g * mach**2
    force, moment = np.zeros(2), 0.0
    quarter = _rotate(np.array([[0.25, 0.0]]), alpha)[0]
    surface = {}
    for name, flip, original in (("upper", 1, upper), ("lower", -1, lower)):
        side = sides[name]
        pts = side["body"] * [1, flip]
        cp = np.array([(s.p - 1) / q for s in side["states"]])
        for a, b, c in zip(pts[:-1], pts[1:], cp):
            d = b - a
            normal = flip * np.array([-d[1], d[0]])          # outward, length = segment length
            f = -c * normal
            r = 0.5 * (a + b) - quarter
            force += f
            moment -= r[0] * f[1] - r[1] * f[0]              # nose-up positive
        surface[name] = dict(x=np.repeat(original[:, 0], 2)[1:-1], cp=np.repeat(cp, 2))
    cd, cl = float(force[0]), float(force[1])
    return dict(shape=shape, mach=mach, alpha=alpha_deg, gamma=g, sides=sides, slip=float(slip),
                cl=cl, cd=cd, cm=float(moment), l_over_d=cl / cd if cd > 1e-12 else np.nan, surface=surface)


def linear_theory(shape, mach, alpha_deg, thickness=0.06, position=0.5):
    """Ackeret's thin-airfoil result (cl, cd)."""
    beta = np.sqrt(mach**2 - 1)
    upper, _ = section(shape, thickness, position)
    d = np.diff(upper, axis=0)
    slope_sq = float(np.sum(d[:, 1]**2 / d[:, 0]))
    a = np.radians(alpha_deg)
    return float(4 * a / beta), float(4 / beta * (a**2 + slope_sq))


def polar(shape, mach, alphas, thickness=0.06, position=0.5, g=1.4):
    out = {k: np.full(len(alphas), np.nan) for k in ("cl", "cd", "cm", "cl_linear", "cd_linear")}
    for i, a in enumerate(alphas):
        out["cl_linear"][i], out["cd_linear"][i] = linear_theory(shape, mach, a, thickness, position)
        try:
            r = solve_airfoil(shape, mach, float(a), thickness, position, g)
        except Detached:
            continue
        for k in ("cl", "cd", "cm"):
            out[k][i] = r[k]
    out["alpha"] = np.asarray(alphas, dtype=float)
    return out


# ------------------------------------------------------------------ pictures
def _cross(d, p):
    return d[0] * p[1] - d[1] * p[0]


def flow_field(result, nx=420, ny=320, x_range=(-0.6, 2.0), y_range=(-1.0, 1.0)) -> dict:
    """Pressure, density, temperature and Mach on a grid (NaN inside the airfoil)."""
    x, y = np.linspace(*x_range, nx), np.linspace(*y_range, ny)
    X, Y = np.meshgrid(x, y)
    up, low = result["sides"]["upper"]["body"], result["sides"]["lower"]["body"] * [1, -1]
    tail = up[-1]
    wake = tail[1] + (X - tail[0]) * np.tan(result["slip"])
    y_top = np.where(X > tail[0], wake, np.interp(X, up[:, 0], up[:, 1]))
    y_bot = np.where(X > tail[0], wake, np.interp(X, low[:, 0], low[:, 1]))
    fields = {k: np.full(X.shape, np.nan) for k in ("mach", "p", "rho", "temperature")}
    free = State(result["mach"], 1.0, 1.0, 0.0)
    for name, flip, region in (("upper", 1, Y >= y_top), ("lower", -1, (Y <= y_bot) & (Y < y_top))):
        for k in fields:
            fields[k][region] = getattr(free, k)
        waves = result["sides"][name]["waves"]
        if not waves:
            continue
        P = (X, flip * Y)
        lead = None
        for wave in waves:
            o = wave["origin"]
            for angle, state in wave["rays"]:
                behind = _cross((np.cos(angle), np.sin(angle)), (P[0] - o[0], P[1] - o[1])) <= 0
                if lead is None:
                    lead = behind
                mask = region & behind & lead
                for k in fields:
                    fields[k][mask] = getattr(state, k)
    return dict(x=x, y=y, **fields)


def wave_lines(result, length=3.0):
    """[(kind, start, end)] for drawing, cut off where they meet the leading wave."""
    lines = []
    for name, flip in (("upper", 1), ("lower", -1)):
        waves = result["sides"][name]["waves"]
        for i, wave in enumerate(waves):
            rays = wave["rays"]
            picks = rays if wave["kind"] == "shock" else rays[::4] + ([rays[-1]] if (len(rays) - 1) % 4 else [])
            o = np.asarray(wave["origin"], dtype=float)
            for angle, _ in picks:
                d = np.array([np.cos(angle), np.sin(angle)])
                reach = length
                if i > 0:
                    lead_o, lead_a = np.asarray(waves[0]["origin"]), waves[0]["rays"][0][0]
                    e = np.array([np.cos(lead_a), np.sin(lead_a)])
                    den = _cross(d, e)
                    if abs(den) > 1e-9:
                        t = _cross(lead_o - o, e) / den
                        if t > 0:
                            reach = min(reach, t)
                lines.append((wave["kind"], o * [1, flip], (o + reach * d) * [1, flip]))
    return lines


# ------------------------------------------------------------------ blunt body
def bow_shock(mach, radius=0.2, g=1.4) -> dict:
    """Detached shock ahead of a 2D cylindrical nose (Billig), with stagnation values."""
    if mach <= 1.2:
        raise ValueError("The bow-shock correlation needs Mach above 1.2.")
    standoff = radius * 0.386 * np.exp(4.67 / mach**2)
    curvature = radius * 1.386 * np.exp(1.8 / (mach - 1) ** 0.75)
    beta = np.arcsin(1 / mach)
    y = np.linspace(-6 * radius, 6 * radius, 301)
    cot2 = 1 / np.tan(beta)**2
    # nose centre at the origin, flow towards +x
    x = -radius - standoff + curvature * cot2 * (np.sqrt(1 + (y * np.tan(beta) / curvature)**2) - 1)
    m2, p2, rho2 = normal_shock(mach, g)
    p0 = p2 * (1 + 0.5 * (g - 1) * m2**2) ** (g / (g - 1))        # pitot pressure ratio
    t0 = 1 + 0.5 * (g - 1) * mach**2
    cp_max = (p0 - 1) / (0.5 * g * mach**2)
    return dict(x=x, y=y, radius=radius, standoff=float(standoff), mach_behind=m2, p_ratio=p2,
                rho_ratio=rho2, stagnation_p=float(p0), stagnation_t=float(t0), cp_max=float(cp_max),
                cd=float(cp_max * 2 / 3))           # modified Newtonian, front half
