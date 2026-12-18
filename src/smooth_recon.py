"""SICM line reconstruction: denoise measured lines along the fast axis, then PCHIP along the slow axis.

Measured pixels are returned unchanged. Hidden rows are interpolated from measured
lines smoothed by a fixed Gaussian kernel (sigma = 1 pixel, radius 4, mirror edges),
which keeps the noise of neighbouring lines out of the reconstructed rows.

Every operation is elementwise IEEE double arithmetic in a fixed order, so the
offline viewer (app/template.html) reproduces the result bit for bit and can check
its SHA-256 digest. Keep both implementations in sync.
"""

import numpy as np

# Gaussian sigma = 1, truncated at 4 sigma, normalized (centre, then distance 1..4).
WEIGHTS = (
    0.39894346935609776,
    0.24197144565660073,
    0.05399112742070441,
    0.0044318616200312655,
    0.00013383062461474175,
)
RADIUS = len(WEIGHTS) - 1


def smooth_lines(vals):
    """Fast-axis smoothing with half-sample mirror edges (d c b a | a b c d)."""
    v = np.asarray(vals, dtype=np.float64)
    W = v.shape[1]
    idx = np.arange(W)
    acc = v * WEIGHTS[0]
    for k in range(1, RADIUS + 1):
        left = idx - k
        left = np.where(left < 0, -left - 1, left)
        right = idx + k
        right = np.where(right > W - 1, 2 * W - 1 - right, right)
        acc = acc + (v[:, left] + v[:, right]) * WEIGHTS[k]
    return acc


def _slopes(rows, s):
    """PCHIP node derivatives (Fritsch-Carlson, SciPy conventions)."""
    h = np.diff(rows).astype(np.float64)[:, None]
    delta = (s[1:] - s[:-1]) / h
    d = np.zeros_like(s)
    if len(rows) == 2:
        d[0] = delta[0]
        d[1] = delta[0]
        return d, h, delta
    h0, h1 = h[:-1], h[1:]
    d0, d1 = delta[:-1], delta[1:]
    w1 = 2.0 * h1 + h0
    w2 = h1 + 2.0 * h0
    same = (d0 * d1) > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (w1 + w2) / (w1 / d0 + w2 / d1)
    d[1:-1] = np.where(same, inner, 0.0)
    for end, (ha, hb, da, db) in (
        (0, (h[0], h[1], delta[0], delta[1])),
        (-1, (h[-1], h[-2], delta[-1], delta[-2])),
    ):
        e = ((2.0 * ha + hb) * da - ha * db) / (ha + hb)
        e = np.where(np.sign(e) != np.sign(da), 0.0, e)
        e = np.where((np.sign(da) != np.sign(db)) & (np.abs(e) > np.abs(3.0 * da)), 3.0 * da, e)
        d[end] = e
    return d, h, delta


def reconstruct_rows(rows, vals, H=200):
    rows = np.asarray(rows)
    vals = np.asarray(vals, dtype=np.float64)
    if rows.ndim != 1 or len(rows) < 2 or np.any(np.diff(rows) <= 0) or rows[0] != 0 or rows[-1] != H - 1:
        raise ValueError("expected sorted unique rows including both image edges")
    s = smooth_lines(vals)
    d, h, _ = _slopes(rows, s)
    out = np.empty((H, vals.shape[1]), dtype=np.float64)
    for j in range(len(rows) - 1):
        a, b = int(rows[j]), int(rows[j + 1])
        if b - a < 2:
            continue
        hj = float(b - a)
        t = (np.arange(a + 1, b, dtype=np.float64) - a)[:, None] / hj
        u = 1.0 - t
        h00 = (1.0 + 2.0 * t) * u * u
        h10 = t * u * u
        h01 = t * t * (3.0 - 2.0 * t)
        h11 = t * t * (t - 1.0)
        p = s[j] * h00 + hj * d[j] * h10 + s[j + 1] * h01 + hj * d[j + 1] * h11
        out[a + 1:b] = np.minimum(np.maximum(p, 0.0), 65535.0)
    out[rows] = vals
    return out


def predict(data, missing, method="linear", prior=None):
    """Drop-in for sicm.predict(..., 'linear') on whole-line masks."""
    rows = np.flatnonzero(~missing.all(axis=1))
    if missing[rows].any():
        raise ValueError("expected whole measured lines")
    return reconstruct_rows(rows, data[rows], data.shape[0]), None
