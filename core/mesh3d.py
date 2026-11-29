"""
AeroLab - airflow around a user's own 3D model

1. Read STL (binary or ASCII) or OBJ.
2. Clean it, orient it and re-mesh it into panels of reasonable size.
3. 3D source panel method: each flat triangle carries a constant source strength,
   found from the condition that no air passes through the surface. The velocity
   of each panel is integrated exactly.

This is steady, incompressible, inviscid flow WITHOUT a wake or Kutta condition.
It shows how air is pushed around a shape. It cannot predict lift, drag,
separation or stall.
"""
import heapq
import struct

import numpy as np

MAX_FILE_BYTES = 8_000_000
MAX_INPUT_FACES = 120_000
TARGET_PANELS = 1400
AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0),
        "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}


# ---------------------------------------------------------------- reading
def load_mesh(name: str, data: bytes) -> np.ndarray:
    """Return triangles as an (n, 3, 3) array."""
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("The file is larger than 8 MB. Export it with fewer triangles.")
    lower = name.lower()
    if lower.endswith(".obj"):
        tris = _read_obj(data.decode("utf-8", errors="replace"))
    elif lower.endswith(".stl"):
        tris = _read_stl(data)
    else:
        raise ValueError("Use an .stl or .obj file. Export STEP, IGES or CAD files as STL first.")
    tris = np.asarray(tris, dtype=float)
    if tris.ndim != 3 or len(tris) < 4:
        raise ValueError("No usable triangles were found in that file.")
    if len(tris) > MAX_INPUT_FACES:
        raise ValueError(f"Too many triangles ({len(tris):,}). The limit is {MAX_INPUT_FACES:,}.")
    if not np.isfinite(tris).all():
        raise ValueError("The file contains coordinates that are not finite numbers.")
    return tris


def _read_stl(data: bytes):
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data, dtype=record, offset=84, count=count)["v"].astype(float)
    verts = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append([float(p) for p in parts[1:]])
    if not verts or len(verts) % 3:
        raise ValueError("That STL file is incomplete or damaged.")
    return np.array(verts).reshape(-1, 3, 3)


def _read_obj(text: str):
    verts, tris = [], []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(p) for p in parts[1:4]])
        elif parts[0] == "f" and len(parts) >= 4:
            ids = [int(p.split("/")[0]) for p in parts[1:]]
            ids = [i - 1 if i > 0 else len(verts) + i for i in ids]
            if min(ids) < 0 or max(ids) >= len(verts):
                raise ValueError("That OBJ file refers to a vertex that does not exist.")
            tris += [[verts[ids[0]], verts[ids[k]], verts[ids[k + 1]]] for k in range(1, len(ids) - 1)]
    return tris


# ---------------------------------------------------------------- preparing
def _weld(tris):
    span = np.ptp(tris.reshape(-1, 3), axis=0).max() or 1.0
    keys = np.round(tris.reshape(-1, 3) / (span * 1e-6)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    verts = tris.reshape(-1, 3)[first]
    faces = inverse.reshape(-1, 3)
    good = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2]))
    return verts, faces[good]


def _areas(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def is_closed(faces) -> bool:
    """Watertight and consistently wound: every directed edge has one opposite."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n = faces.max() + 1
    fwd = np.sort(edges[:, 0] * n + edges[:, 1])
    back = np.sort(edges[:, 1] * n + edges[:, 0])
    return len(np.unique(fwd)) == len(fwd) and np.array_equal(fwd, back)


def _cluster(verts, faces, target):
    """Reduce the triangle count by merging nearby vertices."""
    lo, span = verts.min(axis=0), np.ptp(verts, axis=0).max()
    cells = 200
    while len(faces) > target and cells > 6:
        keys = np.floor((verts - lo) / (span / cells)).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        merged = np.zeros((inverse.max() + 1, 3))
        np.add.at(merged, inverse, verts)
        merged /= np.bincount(inverse)[:, None]
        f = inverse[faces]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        if len(f) <= target:
            return merged, f
        cells = int(cells * 0.85)
    return (merged, f) if cells <= 6 else (verts, faces)


def _collapse(tris, target):
    """Remove triangles by collapsing the shortest edges while keeping the shape:
    the surface stays closed and no face may turn by more than about 25 degrees."""
    verts, faces = _weld(tris)
    faces = [list(f) for f in faces]
    around = [set() for _ in verts]
    for i, f in enumerate(faces):
        for v in f:
            around[v].add(i)
    alive, count = [True] * len(faces), len(faces)

    def neighbours(v):
        return {w for i in around[v] for w in faces[i]} - {v}

    def unit(f):
        n = np.cross(verts[f[1]] - verts[f[0]], verts[f[2]] - verts[f[0]])
        length = np.linalg.norm(n)
        return n / length if length > 1e-12 else None

    def quality(f):                                  # 1 = equilateral, 0 = sliver
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        total = np.sum((a - b)**2) + np.sum((b - c)**2) + np.sum((c - a)**2)
        return 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a)) / max(total, 1e-18)

    heap = [(float(np.linalg.norm(verts[a] - verts[b])), a, b)
            for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))]
    heapq.heapify(heap)
    while heap and count > target:
        _, a, b = heapq.heappop(heap)
        for keep, drop in ((a, b), (b, a)):
            shared = around[keep] & around[drop]
            if len(shared) != 2 or len(neighbours(keep) & neighbours(drop)) != 2:
                continue
            changed = []
            for i in around[drop] - shared:
                new = [keep if v == drop else v for v in faces[i]]
                n0, n1 = unit(faces[i]), unit(new)
                if n1 is None or (n0 is not None and n0 @ n1 < 0.9):
                    break
                if quality(new) < min(0.3, 0.8 * quality(faces[i])):
                    break
                changed.append((i, new))
            else:
                for i in shared:
                    alive[i] = False
                    for v in faces[i]:
                        around[v].discard(i)
                count -= 2
                for i, new in changed:
                    faces[i] = new
                    around[keep].add(i)
                around[drop] = set()
                for w in neighbours(keep):
                    heapq.heappush(heap, (float(np.linalg.norm(verts[keep] - verts[w])), keep, w))
                break
    return verts[np.array([f for f, ok in zip(faces, alive) if ok])]


def _bisect(tris, limit, cap):
    """Split the longest edges (in both triangles that share them, so the surface
    stays closed) until none exceeds limit or the face count reaches cap.
    Returns (triangles, longest edge remaining)."""
    verts, faces = _weld(tris)
    verts, faces = list(verts), [list(f) for f in faces]
    users, heap = {}, []

    def add(i):
        f = faces[i]
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (min(a, b), max(a, b))
            if key not in users:
                users[key] = set()
                heapq.heappush(heap, (-float(np.linalg.norm(verts[a] - verts[b])), key))
            users[key].add(i)

    for i in range(len(faces)):
        add(i)
    longest = 0.0
    while heap:
        negative, key = heapq.heappop(heap)
        longest = -negative
        shared = list(users.get(key, ()))
        if longest <= limit or len(faces) + len(shared) > cap:
            break
        verts.append((verts[key[0]] + verts[key[1]]) / 2)
        mid = len(verts) - 1
        del users[key]
        for i in shared:
            f = faces[i]
            for k in range(3):
                a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                if {a, b} == set(key):
                    break
            for u, v in ((a, b), (b, c), (c, a)):
                users.get((min(u, v), max(u, v)), set()).discard(i)
            faces[i] = [a, mid, c]
            faces.append([mid, b, c])
            add(i)
            add(len(faces) - 1)
    return np.array(verts)[np.array(faces)], longest


def _remesh(tris):
    """Break long thin triangles into panels, simplifying first if necessary."""
    size = np.ptp(tris.reshape(-1, 3), axis=0).max()
    edges = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2)
    if edges.max() <= size / 6:
        return tris                                  # already fine enough
    base = tris
    for _ in range(6):
        result, longest = _bisect(base, size / 14, int(TARGET_PANELS * 1.15))
        if longest <= size / 8:
            break
        smaller = _collapse(base, int(len(base) * 0.65))
        if len(smaller) >= len(base):
            break
        base = smaller
    return result


def prepare(tris, forward="-X", up="+Y", length=10.0):
    """Orient (nose to -x, up to +y), scale and re-mesh. Returns (panels, info)."""
    f = np.array(AXES[forward], dtype=float)
    u = np.array(AXES[up], dtype=float)
    if abs(f @ u) > 0.5:
        raise ValueError("The nose direction and the up direction must be on different axes.")
    x_axis = -f
    rot = np.array([x_axis, u, np.cross(x_axis, u)])
    tris = tris @ rot.T
    lo, hi = tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0)
    size = hi - lo
    if size.max() <= 0:
        raise ValueError("The model has no size.")
    original = size.copy()
    tris = (tris - (lo + hi) / 2) * (length / size.max())
    verts, faces = _weld(tris)
    if len(faces) < 4:
        raise ValueError("The model collapsed to almost nothing. Check the file.")
    closed = is_closed(faces)
    n_input = len(faces)
    reduced = len(faces) > TARGET_PANELS
    if len(faces) > 20000:                         # very dense: merge vertices first
        verts, faces = _cluster(verts, faces, 20000)
    tris = verts[faces]
    if len(tris) > TARGET_PANELS:
        tris = _collapse(tris, TARGET_PANELS)
    if len(tris) > 2 * TARGET_PANELS:              # shape would not simplify gently
        verts, faces = _cluster(*_weld(tris), TARGET_PANELS)
        tris = verts[faces]
    tris = tris[_areas(tris) > 1e-8 * length**2]
    if np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) < 0:
        tris = tris[:, ::-1]                       # make normals point outward
    tris = _remesh(tris)
    tris = tris[_areas(tris) > 1e-8 * length**2]
    if len(tris) < 4:
        raise ValueError("The model has no usable surface.")
    return tris, dict(closed=closed, reduced=reduced, input_faces=n_input, panels=len(tris), size=original)


# ---------------------------------------------------------------- panel method
class SourcePanels3D:
    def __init__(self, tris, alpha_deg=0.0):
        self.tris = np.asarray(tris, dtype=float)
        a, b, c = self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]
        cross = np.cross(b - a, c - a)
        self.area = 0.5 * np.linalg.norm(cross, axis=1)
        self.normal = cross / (2 * self.area)[:, None]
        self.centre = (a + b + c) / 3
        edges = np.stack([b - a, c - b, a - c], axis=1)
        self.edge_len = np.linalg.norm(edges, axis=2)
        self.edge_out = np.cross(edges / self.edge_len[..., None], self.normal[:, None, :])
        al = np.radians(alpha_deg)
        self.stream = np.array([np.cos(al), np.sin(al), 0.0])
        n = len(self.tris)
        A = np.empty((n, n))
        for s in range(0, n, 100):
            rows = slice(s, s + 100)
            V, _ = self._influence(self.centre[rows], own=np.arange(s, min(s + 100, n)))
            A[rows] = np.einsum("ijk,ik->ij", V, self.normal[rows])
        self.sigma = np.linalg.solve(A, -self.normal @ self.stream)

    def _influence(self, points, own=None):
        """Velocity at points from unit source panels: (m, n, 3), and solid angles."""
        r = self.tris[None, :, :, :] - points[:, None, None, :]       # (m, n, 3 corners, 3)
        d = np.sqrt(np.einsum("mnij,mnij->mni", r, r))
        r_next, d_next = np.roll(r, -1, axis=2), np.roll(d, -1, axis=2)
        total = d + d_next
        q = np.log((total + self.edge_len) / np.maximum(total - self.edge_len, 1e-9))
        tangential = np.einsum("mni,nik->mnk", q, self.edge_out)
        a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
        da, db, dc = d[:, :, 0], d[:, :, 1], d[:, :, 2]
        num = np.einsum("mnk,mnk->mn", a, np.cross(b, c))
        den = (da * db * dc + np.einsum("mnk,mnk->mn", a, b) * dc
               + np.einsum("mnk,mnk->mn", b, c) * da + np.einsum("mnk,mnk->mn", c, a) * db)
        omega = -2 * np.arctan2(num, den)
        if own is not None:                                # a panel seen from its outer face
            omega[np.arange(len(points)), own] = 2 * np.pi
        V = (tangential + omega[..., None] * self.normal[None, :, :]) / (4 * np.pi)
        return V, omega

    def surface_velocity(self):
        out = np.empty_like(self.centre)
        n = len(self.tris)
        for s in range(0, n, 100):
            V, _ = self._influence(self.centre[s:s + 100], own=np.arange(s, min(s + 100, n)))
            out[s:s + 100] = self.stream + np.einsum("ijk,j->ik", V, self.sigma)
        return out

    def surface_cp(self):
        v = self.surface_velocity()
        return 1 - np.sum(v**2, axis=1)

    def velocity(self, points):
        """(velocity, inside_flag) at arbitrary points."""
        vel = np.empty_like(points)
        inside = np.empty(len(points), dtype=bool)
        for s in range(0, len(points), 100):
            V, omega = self._influence(points[s:s + 100])
            vel[s:s + 100] = self.stream + np.einsum("ijk,j->ik", V, self.sigma)
            inside[s:s + 100] = np.abs(omega.sum(axis=1)) > 2 * np.pi
        return vel, inside

    def streamlines(self, n_across=9, n_up=5, steps=110):
        """Paths of shape (steps+1, lines, 3) and the local speed along them."""
        pts = self.tris.reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        length = max(hi[0] - lo[0], 0.4 * (hi - lo).max())
        start_x, end_x = lo[0] - 0.45 * length, hi[0] + 0.6 * length
        pad = 0.18 * (hi - lo).max()
        z = np.linspace(lo[2] - 0.4 * pad, hi[2] + 0.4 * pad, n_across)
        y = np.linspace(lo[1] - pad, hi[1] + pad, n_up)
        yy, zz = np.meshgrid(y, z)
        shift = np.tan(np.arcsin(self.stream[1])) * (start_x - (lo[0] + hi[0]) / 2)
        p = np.column_stack([np.full(yy.size, start_x), yy.ravel() + shift, zz.ravel()])
        h = (end_x - start_x) / (steps * 0.92)
        paths, speeds = [p.copy()], []
        alive = np.ones(len(p), dtype=bool)
        for _ in range(steps):
            new, speed = np.full_like(p, np.nan), np.full(len(p), np.nan)
            idx = np.where(alive)[0]
            if len(idx):
                v1, _ = self.velocity(p[idx])
                s1 = np.linalg.norm(v1, axis=1)
                mid = p[idx] + 0.5 * h * v1 / np.maximum(s1, 1e-6)[:, None]
                v2, inside = self.velocity(mid)
                step = p[idx] + h * v2 / np.maximum(np.linalg.norm(v2, axis=1), 1e-6)[:, None]
                keep = ~inside & (step[:, 0] < end_x) & (s1 < 3)
                speed[idx] = np.minimum(s1, 3)
                new[idx[keep]] = step[keep]
                alive[idx[~keep]] = False
            p = new
            paths.append(p.copy())
            speeds.append(speed)
        speeds.append(speeds[-1])
        return np.array(paths), np.array(speeds)


def rotate_to_wind(points, alpha_deg):
    """Rotate body-frame points so the wind is horizontal and the nose pitches up."""
    a = np.radians(alpha_deg)
    rot = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return points @ rot.T
