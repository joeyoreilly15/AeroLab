"""AeroLab - drawing geometry for a wing: 3D surface, top view and front view."""
import numpy as np


def surface(wing, section, stations=25):
    """X, Y, Z grids (spanwise x around-the-airfoil) of the wing built from its section."""
    y = np.linspace(-wing.span / 2, wing.span / 2, 2 * (stations // 2) * 3 + 1)
    chord = wing.chord(y)[:, None]
    x_le, z0 = wing.leading_edge(y)
    twist = np.radians(wing.twist_deg) * (np.abs(y) / (wing.span / 2))[:, None]
    dx = (section[None, :, 0] - 0.25) * chord
    dz = section[None, :, 1] * chord
    X = x_le[:, None] + 0.25 * chord + dx * np.cos(twist) + dz * np.sin(twist)
    Z = z0[:, None] - dx * np.sin(twist) + dz * np.cos(twist)
    return X, np.repeat(y[:, None], section.shape[0], axis=1), Z


def planform(wing):
    """Top view in (span position y, distance aft x)."""
    half = wing.span / 2
    y = np.array([-half, 0.0, half])
    le = wing.leading_edge(y)[0]
    te = le + wing.chord(y)
    outline = np.column_stack([np.r_[y, y[::-1], y[0]], np.r_[le, te[::-1], le[0]]])
    quarter = np.column_stack([y, le + 0.25 * wing.chord(y)])
    lam = wing.tip_chord / wing.root_chord
    y_mac = wing.span / 6 * (1 + 2 * lam) / (1 + lam)
    x_mac = float(wing.leading_edge(y_mac)[0])
    mac = np.array([[y_mac, x_mac], [y_mac, x_mac + wing.mac]])
    low, high = float(le.min()), float(te.max())
    pad = 0.22 * max(high - low, 0.1 * wing.span)
    labels = [(0.0, low - 0.55 * pad, f"Span {wing.span:g} m"),
              (-0.12 * wing.span, float(wing.root_chord / 2), f"Root {wing.root_chord:g} m"),
              (0.9 * half, float(te[2]) + 0.55 * pad, f"Tip {wing.tip_chord:g} m")]
    return dict(outline=outline, quarter=quarter, mac=mac, low=low - pad, high=high + pad, labels=labels)


def front_view(wing):
    y = np.array([-wing.span / 2, 0.0, wing.span / 2])
    return np.column_stack([y, wing.leading_edge(y)[1]])
