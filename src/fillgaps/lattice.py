"""
Structural / periodic prior for STEM (and any crystalline image).

1. Detect the two reciprocal lattice vectors g1, g2 from a quick first fill
   (the fill is a low-pass, so mask-induced spectral aliases are suppressed and
   the true low-order Bragg peaks dominate).
2. Refine them to sub-0.01-bin precision by maximising the non-uniform DFT
   |sum_o r(x_o) exp(-2 pi i g.x_o)| over MEASURED pixels only.
3. Build the unit-cell motif by folding every measured pixel into fractional
   cell coordinates (u, v) = (g1.x, g2.x) mod 1 and averaging: every scan line
   samples different phases of the cell, so the motif is complete even when
   most lines are skipped.
4. Prior mean = trend + alpha(x) * motif(u(x), v(x)), alpha = local contrast
   (thickness / defocus modulation). The GP then only models deviations from
   the perfect crystal (vacancies, defects, noise) -> lattice is preserved.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import minimize
from .gp import normconv


def _peaks(img, n=12, rmin=3):
    h, w = img.shape
    x = (img - img.mean()) * np.outer(np.hanning(h), np.hanning(w))
    P = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
    yy, xx = np.indices(P.shape)
    ky, kx = (yy - h // 2) / h, (xx - w // 2) / w       # cycles / pixel
    P[np.hypot(yy - h // 2, xx - w // 2) < rmin] = 0
    P[(ky < 0) | ((ky == 0) & (kx <= 0))] = 0            # half plane
    loc = (P == maximum_filter(P, 5)) & (P > 0)
    idx = np.flatnonzero(loc.ravel())
    idx = idx[np.argsort(P.ravel()[idx])[::-1][:n]]
    return np.stack([ky.ravel()[idx], kx.ravel()[idx]], 1), P.ravel()[idx]


def _ndft_power(g, coords, vals):
    ph = coords @ g
    return np.abs(np.sum(vals * np.exp(-2j * np.pi * ph))) ** 2


def refine_vector(g0, coords, vals, step):
    res = minimize(lambda g: -_ndft_power(g, coords, vals), g0, method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-9, initial_simplex=[g0, g0 + [step, 0], g0 + [0, step]],
                                maxiter=200))
    return res.x


def detect_lattice(filled, resid, mask, rng=0, max_pts=60000):
    """Return (g1, g2) in cycles/pixel as (gy, gx) or None if the image is not periodic."""
    h, w = filled.shape
    cand, pw = _peaks(filled - gaussian_filter(filled, 8))
    if len(cand) < 2:
        return None
    rng = np.random.default_rng(rng)
    oy, ox = np.nonzero(mask)
    sel = rng.choice(oy.size, size=min(max_pts, oy.size), replace=False)
    coords = np.stack([oy[sel], ox[sel]], 1).astype(np.float64)
    vals = resid[oy[sel], ox[sel]].astype(np.float64)
    vals = vals - vals.mean()
    step = 0.5 / max(h, w)
    g1 = cand[0]
    g2 = None
    for c in cand[1:]:
        s = abs(g1[0] * c[1] - g1[1] * c[0]) / (np.linalg.norm(g1) * np.linalg.norm(c))
        if s > 0.3:
            g2 = c
            break
    if g2 is None:
        return None
    out = []
    for g in (g1, g2):
        g = refine_vector(g, coords, vals, step)
        # sub-harmonic check: is g actually a 2nd-order peak?
        half = refine_vector(g / 2, coords, vals, step / 2)
        if _ndft_power(half, coords, vals) > 0.1 * _ndft_power(g, coords, vals):
            g = half
        out.append(g)
    return np.array(out)


def unit_cell_template(resid, mask, G, bins=32, smooth=0.8):
    h, w = resid.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u = np.mod(G[0, 0] * yy + G[0, 1] * xx, 1.0)
    v = np.mod(G[1, 0] * yy + G[1, 1] * xx, 1.0)
    iu = np.minimum((u * bins).astype(int), bins - 1)
    iv = np.minimum((v * bins).astype(int), bins - 1)
    flat = (iu * bins + iv)[mask]
    s = np.bincount(flat, resid[mask], bins * bins).reshape(bins, bins)
    s2 = np.bincount(flat, resid[mask] ** 2, bins * bins).reshape(bins, bins)
    c = np.bincount(flat, None, bins * bins).reshape(bins, bins)
    sm = lambda a: gaussian_filter(a, smooth, mode="wrap")
    motif = sm(s) / np.maximum(sm(c), 1e-6)
    var = np.maximum(sm(s2) / np.maximum(sm(c), 1e-6) - motif ** 2, 0)
    coords = np.stack([u * bins - 0.5, v * bins - 0.5])
    T = map_coordinates(motif, coords, order=1, mode="grid-wrap")
    Tv = map_coordinates(var, coords, order=1, mode="grid-wrap")
    return T.astype(np.float32), Tv.astype(np.float32), motif, c


def lattice_prior(y, mask, trend, contrast_sigma=None, bins=32, min_r2=0.5):
    """
    Returns (prior_mean_addition, info). prior_mean_addition = alpha * template
    (zeros if no convincing lattice is found).
    """
    resid = np.where(mask, y - trend, 0).astype(np.float32)
    filled, _ = normconv(np.where(mask, y, 0), mask, 1.5)
    filled[mask] = y[mask]
    G = detect_lattice(filled, resid, mask)
    if G is None:
        return np.zeros_like(y), dict(lattice=False)
    T, Tv, motif, counts = unit_cell_template(resid, mask, G, bins=bins)
    period = 1.0 / np.linalg.norm(G, axis=1)
    cs = contrast_sigma or float(3 * period.max())
    num, _ = normconv(resid * T, mask, cs)
    den, _ = normconv(T * T, mask, cs)
    alpha = np.clip(num / np.maximum(den, 1e-9), 0.0, 3.0)
    add = (alpha * T).astype(np.float32)
    r = resid[mask]
    r2 = 1 - np.var(r - add[mask]) / (np.var(r) + 1e-12)
    info = dict(lattice=bool(r2 >= min_r2), g=G.tolist(), period_px=period.tolist(),
                r2=float(r2), empty_bins=int((counts == 0).sum()))
    if r2 < min_r2:
        return np.zeros_like(y), info
    return add, info


def validated_lattice(y, mask, trend):
    """Gate the periodic prior by out-of-sample error on observed rows."""
    from .gp import robust_trend

    def reject(reason, **info):
        return np.zeros_like(y), dict(lattice=False, reason=reason, **info)

    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size < 12:
        return reject("insufficient measured rows")
    held = np.random.default_rng(921).choice(rows, size=round(.2*rows.size), replace=False)
    train = mask.copy()
    train[held] = False
    valid = mask & ~train
    x = np.where(train, y, 0).astype(np.float32)
    base = robust_trend(x, train, max(8., min(y.shape)/16))
    add, fit = lattice_prior(x, train, base, min_r2=0.)
    if not fit["lattice"]:
        return reject("no training lattice")
    residual = (y[valid] - base[valid]).astype(float)
    energy = residual @ residual
    if energy <= 1e-12:
        return reject("no validation contrast")
    error = residual - add[valid]
    gain = float(1 - (error @ error)/energy)
    if not np.isfinite(gain) or gain < .10:
        return reject("insufficient predictive gain", held_gain=gain)
    add, info = lattice_prior(y, mask, trend, min_r2=0.)
    if not info["lattice"]:
        return reject("full refit failed", held_gain=gain)
    return add, dict(info, held_gain=gain, reason="accepted")
