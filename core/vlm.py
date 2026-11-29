"""
AeroLab - 3D wing analysis: vortex lattice method (the approach used by XFLR5)

Horseshoe vortices on the camber surface (boundary condition linearised onto a
flat lattice with dihedral), bound vortex at panel quarter chord, control point at
three-quarter chord, wake trailing along x.
Induced drag from the Trefftz plane. Profile drag, optionally, by looking up each
spanwise strip's lift coefficient in 2D polars. Incompressible, attached flow.
"""
from dataclasses import dataclass

import numpy as np

from core.airfoil import camber_line, parse_naca4


@dataclass(frozen=True)
class Wing:
    span: float = 10.0          # m, tip to tip
    root_chord: float = 1.5     # m
    tip_chord: float = 1.0      # m
    sweep_deg: float = 0.0      # quarter-chord sweep
    dihedral_deg: float = 0.0
    twist_deg: float = 0.0      # tip incidence relative to root (negative = washout)
    airfoil: str = "2412"

    @property
    def area(self):
        return self.span * (self.root_chord + self.tip_chord) / 2

    @property
    def aspect_ratio(self):
        return self.span**2 / self.area

    @property
    def mac(self):
        lam = self.tip_chord / self.root_chord
        return 2 / 3 * self.root_chord * (1 + lam + lam**2) / (1 + lam)

    def chord(self, y):
        eta = np.abs(y) / (self.span / 2)
        return self.root_chord + (self.tip_chord - self.root_chord) * eta

    def leading_edge(self, y):
        ay = np.abs(y)
        quarter = 0.25 * self.root_chord + ay * np.tan(np.radians(self.sweep_deg))
        return quarter - 0.25 * self.chord(y), ay * np.tan(np.radians(self.dihedral_deg))


class VortexLattice:
    def __init__(self, wing: Wing, n_span: int = 40, n_chord: int = 6):
        self.wing = wing
        self.ns, self.nc = ns, nc = n_span, n_chord
        b2 = wing.span / 2
        t = np.linspace(0, np.pi, ns + 1)
        ye = -b2 * np.cos(t)                                   # cosine spaced strip edges
        yc = -b2 * np.cos(0.5 * (t[:-1] + t[1:]))
        self.y_edges, self.y = ye, yc
        self.chords = wing.chord(yc)
        m, p, _ = parse_naca4(wing.airfoil)

        def point(y, xi):
            xle, z = wing.leading_edge(y)
            return np.stack([xle + xi * wing.chord(y), y, z], axis=-1)

        A, B, C, slope, twist = [], [], [], [], []
        for j in range(nc):
            xq, xc = (j + 0.25) / nc, (j + 0.75) / nc
            A.append(point(ye[:-1], xq))
            B.append(point(ye[1:], xq))
            C.append(point(yc, xc))
            slope.append(np.full(ns, camber_line(xc, m, p)[1]))
            twist.append(np.radians(wing.twist_deg) * np.abs(yc) / b2)
        self.A, self.B, self.C = (np.concatenate(v) for v in (A, B, C))
        self.slope = np.concatenate(slope)
        self.twist = np.concatenate(twist)
        dih = np.radians(wing.dihedral_deg) * np.sign(self.C[:, 1])
        self.normal = np.stack([np.zeros_like(dih), -np.sin(dih), np.cos(dih)], axis=-1)
        V = self._induced(self.C)
        self.aic = np.einsum("ijk,ik->ij", V, self.normal)

    def _induced(self, P):
        """Velocity at points P from unit-strength horseshoes: (len(P), n, 3)."""
        A, B = self.A[None, :, :], self.B[None, :, :]
        r1, r2 = P[:, None, :] - A, P[:, None, :] - B
        n1, n2 = np.linalg.norm(r1, axis=-1), np.linalg.norm(r2, axis=-1)
        cr = np.cross(r1, r2)
        c2 = np.sum(cr**2, axis=-1)
        r0 = B - A
        k = np.sum(r0 * (r1 / n1[..., None] - r2 / n2[..., None]), axis=-1)
        V = cr * (np.where(c2 > 1e-12, k / np.maximum(c2, 1e-12), 0) / (4 * np.pi))[..., None]
        for r, n, sign in ((r2, n2, 1), (r1, n1, -1)):       # trailing legs to +x infinity
            den = r[..., 1]**2 + r[..., 2]**2
            fac = np.where(den > 1e-12, (1 + r[..., 0] / n) / np.maximum(den, 1e-12), 0) / (4 * np.pi)
            leg = np.stack([np.zeros_like(fac), -r[..., 2] * fac, r[..., 1] * fac], axis=-1)
            V = V + sign * leg
        return V

    def solve(self, alpha_deg: float) -> dict:
        w, a = self.wing, np.radians(alpha_deg)
        # tangency: V.n = 0 with local incidence from twist and camber
        local = self.twist - np.arctan(self.slope)
        rhs = -(np.cos(a) * local + np.sin(a) * self.normal[:, 2])
        gamma = np.linalg.solve(self.aic, rhs)
        strip = gamma.reshape(self.nc, self.ns).sum(axis=0)
        dy = np.diff(self.y_edges)
        CL = float(2 * np.sum(strip * dy) / w.area)
        # moment about the quarter chord of the mean aerodynamic chord
        lam = w.tip_chord / w.root_chord
        y_mac = w.span / 6 * (1 + 2 * lam) / (1 + lam)
        x_ref = w.leading_edge(y_mac)[0] + 0.25 * w.mac
        dyp = np.tile(dy, self.nc)
        arm = 0.5 * (self.A[:, 0] + self.B[:, 0]) - x_ref
        Cm = float(-2 * np.sum(gamma * dyp * arm) / (w.area * w.mac))
        CDi = self._trefftz(strip)
        cl_local = 2 * strip / self.chords
        e = CL**2 / (np.pi * w.aspect_ratio * CDi) if CDi > 1e-9 else float("nan")
        return dict(alpha=float(alpha_deg), CL=CL, CDi=CDi, Cm=Cm, e=float(e), y=self.y,
                    cl_local=cl_local, circulation=strip, chords=self.chords, dy=dy,
                    gamma=gamma.reshape(self.nc, self.ns))

    def _trefftz(self, strip):
        w = self.wing
        tan_d = np.tan(np.radians(w.dihedral_deg))
        pe = np.stack([self.y_edges, np.abs(self.y_edges) * tan_d], axis=-1)
        pc = np.stack([self.y, np.abs(self.y) * tan_d], axis=-1)
        seg = np.diff(pe, axis=0)
        length = np.linalg.norm(seg, axis=1)
        normal = np.stack([-seg[:, 1], seg[:, 0]], axis=-1) / length[:, None]
        strength = np.diff(np.r_[0, strip, 0])             # shed vortex strengths
        vel = np.zeros((self.ns, 2))
        for k, g in enumerate(strength):
            r = pc - pe[k]
            r2 = np.sum(r**2, axis=1)
            # a bound vortex of +Gamma pointing +y sheds -dGamma along +x
            vel += (-g / (2 * np.pi * r2))[:, None] * np.stack([-r[:, 1], r[:, 0]], axis=-1)
        wn = np.sum(vel * normal, axis=1)
        return float(-np.sum(strip * wn * length) / w.area)


def profile_drag(wing: Wing, sol: dict, polars: dict, re_per_metre: float) -> tuple:
    """Strip-theory profile drag.

    polars: {reynolds_number: 2D polar dict}. Returns (CD_profile, stalled_fraction):
    the fraction of wing area whose lift coefficient is beyond the 2D data.
    Wingtip strips use the nearest 2D value like any other strip.
    """
    reynolds = sorted(polars)
    curves = []
    for re in reynolds:
        cl, cd = polars[re]["cl"], polars[re]["cd"]
        hi = int(np.argmax(cl)) + 1                      # keep only the pre-stall branch
        lo = int(np.argmin(cl[:hi]))
        order = np.argsort(cl[lo:hi])
        curves.append((cl[lo:hi][order], cd[lo:hi][order]))
    drag, beyond = np.zeros_like(sol["y"]), np.zeros_like(sol["y"], dtype=bool)
    for i, (cl, chord) in enumerate(zip(sol["cl_local"], sol["chords"])):
        values = [np.interp(cl, c, d) for c, d in curves]
        drag[i] = np.interp(np.log(re_per_metre * chord), np.log(reynolds), values)
        beyond[i] = any(cl > c[-1] + 0.01 or cl < c[0] - 0.01 for c, _ in curves)
    area = sol["chords"] * sol["dy"]
    return float(np.sum(drag * area) / wing.area), float(np.sum(area[beyond]) / np.sum(area))
