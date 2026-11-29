"""
AeroLab - 2D inviscid panel method (Hess-Smith)

Each panel carries a constant source strength; one constant vortex strength is
shared by all panels. Flow tangency at panel midpoints plus the Kutta condition
give a linear system. It is solved once for 0 and 90 degrees; any angle of attack
follows by superposition. Chord = 1, free-stream speed = 1.
"""
import numpy as np


class PanelSolver:
    def __init__(self, pts):
        """pts: (N+1, 2) outline in Selig order (see core.airfoil)."""
        p = np.asarray(pts, dtype=float)[::-1]          # clockwise: lower surface first
        self.nodes = p
        d = np.diff(p, axis=0)
        self.length = np.hypot(d[:, 0], d[:, 1])
        self.theta = np.arctan2(d[:, 1], d[:, 0])
        self.mid = 0.5 * (p[:-1] + p[1:])
        n = self.n = len(d)
        src_n, src_t = self._influence(self.mid, self.theta, on_surface=True)
        # velocity along each panel's normal (n) and tangent (t)
        an, bn = src_n
        at, bt = src_t
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = an
        A[:n, n] = bn.sum(axis=1)
        A[n, :n] = at[0] + at[-1]
        A[n, n] = bt[0].sum() + bt[-1].sum()
        rhs = np.zeros((n + 1, 2))
        for k, alpha in enumerate((0.0, np.pi / 2)):
            rhs[:n, k] = np.sin(self.theta - alpha)
            rhs[n, k] = -(np.cos(self.theta[0] - alpha) + np.cos(self.theta[-1] - alpha))
        sol = np.linalg.solve(A, rhs)
        self._sigma, self._gamma = sol[:n], sol[n]
        self._vt = np.column_stack([
            np.cos(self.theta - a) + at @ self._sigma[:, k] + bt.sum(axis=1) * self._gamma[k]
            for k, a in enumerate((0.0, np.pi / 2))])

    def _influence(self, pts, theta, on_surface):
        a, b = self.nodes[:-1], self.nodes[1:]
        dx0 = pts[:, 0, None] - a[None, :, 0]
        dy0 = pts[:, 1, None] - a[None, :, 1]
        dx1 = pts[:, 0, None] - b[None, :, 0]
        dy1 = pts[:, 1, None] - b[None, :, 1]
        lnr = 0.5 * np.log((dx1**2 + dy1**2 + 1e-18) / (dx0**2 + dy0**2 + 1e-18))
        beta = np.arctan2(dy1 * dx0 - dx1 * dy0, dx1 * dx0 + dy1 * dy0)
        if on_surface:
            np.fill_diagonal(beta, np.pi)
        dth = theta[:, None] - self.theta[None, :]
        s, c = np.sin(dth), np.cos(dth)
        tp = 2 * np.pi
        normal = ((s * lnr + c * beta) / tp, (c * lnr - s * beta) / tp)
        tangent = ((s * beta - c * lnr) / tp, (s * lnr + c * beta) / tp)
        return normal, tangent

    def solve(self, alpha_deg: float) -> dict:
        a = np.radians(alpha_deg)
        w = np.array([np.cos(a), np.sin(a)])
        vt = self._vt @ w
        cp = 1 - vt**2
        gamma = float(self._gamma @ w)
        return dict(alpha=alpha_deg, vt=vt, cp=cp, mid=self.mid, length=self.length,
                    sigma=self._sigma @ w, gamma=gamma, **self.forces(cp, alpha_deg))

    def forces(self, cp, alpha_deg) -> dict:
        """Lift, pressure drag (should be near zero) and quarter-chord moment."""
        a = np.radians(alpha_deg)
        dx = self.length * np.cos(self.theta)
        dy = self.length * np.sin(self.theta)
        fx, fy = np.sum(cp * dy), -np.sum(cp * dx)
        cm = np.sum(cp * (dx * (self.mid[:, 0] - 0.25) + dy * self.mid[:, 1]))
        return dict(cl=float(fy * np.cos(a) - fx * np.sin(a)),
                    cdp=float(fx * np.cos(a) + fy * np.sin(a)), cm=float(cm))

    def velocity(self, sol, pts):
        """Velocity (u, v) at arbitrary points outside the airfoil."""
        pts = np.asarray(pts, dtype=float)
        zero = np.zeros(len(pts))
        (an, bn), (at, bt) = self._influence(pts, zero, on_surface=False)
        a = np.radians(sol["alpha"])
        # with theta = 0 the tangent is +x and the normal used above is -y
        u = np.cos(a) + at @ sol["sigma"] + bt.sum(axis=1) * sol["gamma"]
        v = np.sin(a) - (an @ sol["sigma"] + bn.sum(axis=1) * sol["gamma"])
        return u, v
