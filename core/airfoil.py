"""
AeroLab - airfoil geometry (chord = 1).

Coordinate order everywhere ("Selig order"): trailing edge -> upper surface ->
leading edge -> lower surface -> trailing edge, as an (N, 2) array.
"""
import numpy as np


def parse_naca4(code: str):
    """'2412' -> (m=0.02, p=0.4, t=0.12). Raises ValueError with a readable message."""
    code = str(code).strip().upper().replace("NACA", "").strip()
    if len(code) != 4 or any(c not in "0123456789" for c in code):
        raise ValueError("Type exactly four digits, for example 2412.")
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    if t == 0:
        raise ValueError("The last two digits are the thickness, so they cannot be 00.")
    if m > 0 and p == 0:
        raise ValueError("A cambered airfoil needs a camber position: the second digit cannot be 0.")
    if m == 0:
        p = 0.0
    return m, p, t


def camber_line(x, m, p):
    """Camber height and slope of a NACA 4-digit mean line."""
    x = np.asarray(x, dtype=float)
    if m == 0 or p == 0:
        return np.zeros_like(x), np.zeros_like(x)
    fore = x < p
    yc = np.where(fore, m / p**2 * (2 * p * x - x**2),
                  m / (1 - p)**2 * (1 - 2 * p + 2 * p * x - x**2))
    slope = np.where(fore, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    return yc, slope


def naca4(code: str, points_per_side: int = 81) -> np.ndarray:
    """NACA 4-digit section with a closed trailing edge and cosine spacing."""
    m, p, t = parse_naca4(code)
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, points_per_side)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    yc, slope = camber_line(x, m, p)
    th = np.arctan(slope)
    upper = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])
    lower = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])
    pts = np.vstack([upper[::-1], lower[1:]])
    pts[0] = pts[-1] = 0.5 * (pts[0] + pts[-1])
    return pts


def normalise(pts) -> np.ndarray:
    """Move the leading edge to (0,0), the trailing edge to (1,0), Selig order."""
    pts = np.asarray(pts, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]
    pts = pts[keep]
    if len(pts) < 10:
        raise ValueError("An airfoil needs at least 10 distinct points.")
    te = 0.5 * (pts[0] + pts[-1])
    le = pts[np.argmax(np.linalg.norm(pts - te, axis=1))]
    chord = te - le
    length = np.linalg.norm(chord)
    c, s = chord / length
    rel = (pts - le) / length
    out = np.column_stack([rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c])
    # Counter-clockwise (positive area) means upper surface first.
    x, y = out[:, 0], out[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        out = out[::-1]
    return out


def parse_dat(text: str):
    """Read a Selig or Lednicer .dat file. Returns (name, points)."""
    name, rows = "Imported airfoil", []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if not parts:
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            if not rows:
                name = line.strip()[:60]
            continue
        rows.append((x, y))
    if not rows:
        raise ValueError("No coordinates found in that file.")
    if rows[0][0] > 1.5 and rows[0][1] > 1.5:          # Lednicer: point counts first
        n_up = int(round(rows[0][0]))
        body = rows[1:]
        rows = body[:n_up][::-1] + body[n_up + 1:]
    pts = np.array(rows, dtype=float)
    if not np.all(np.isfinite(pts)):
        raise ValueError("The file contains values that are not finite numbers.")
    return name, normalise(pts)


def _spline(t, y, tq):
    """Natural cubic spline through (t, y), evaluated at tq."""
    n = len(t)
    h = np.diff(t)
    A = np.zeros((n, n))
    r = np.zeros(n)
    A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, r)
    i = np.clip(np.searchsorted(t, tq) - 1, 0, n - 2)
    a, b = t[i + 1] - tq, tq - t[i]
    return ((M[i] * a**3 + M[i + 1] * b**3) / (6 * h[i])
            + (y[i] / h[i] - M[i] * h[i] / 6) * a + (y[i + 1] / h[i] - M[i + 1] * h[i] / 6) * b)


def repanel(pts, n_panels: int = 160) -> np.ndarray:
    """Spline the outline and redistribute points, dense at both edges."""
    pts = normalise(pts)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    i_le = int(np.argmin(pts[:, 0]))
    half = n_panels // 2
    c = 0.5 * (1 - np.cos(np.linspace(0, np.pi, half + 1)))
    sq = np.r_[c * s[i_le], s[i_le] + c[1:] * (s[-1] - s[i_le])]
    return np.column_stack([_spline(s, pts[:, 0], sq), _spline(s, pts[:, 1], sq)])


def surfaces(pts, x=None):
    """(x, y_upper, y_lower) sampled on common x stations."""
    pts = np.asarray(pts)
    i = int(np.argmin(pts[:, 0]))
    up, lo = pts[:i + 1][::-1], pts[i:]
    if x is None:
        x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 101)))
    return x, np.interp(x, up[:, 0], up[:, 1]), np.interp(x, lo[:, 0], lo[:, 1])


def properties(pts) -> dict:
    x, yu, yl = surfaces(pts)
    t, yc = yu - yl, 0.5 * (yu + yl)
    return dict(thickness=float(t.max()), thickness_x=float(x[t.argmax()]),
                camber=float(yc[np.abs(yc).argmax()]), camber_x=float(x[np.abs(yc).argmax()]),
                min_thickness=float(t[1:-1].min()))


def to_dat(name: str, pts) -> str:
    return name + "\n" + "\n".join(f"{x: .6f} {y: .6f}" for x, y in pts) + "\n"
