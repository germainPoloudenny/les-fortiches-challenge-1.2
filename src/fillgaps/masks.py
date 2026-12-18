"""
Sampling masks for scanning microscopes.

Convention everywhere in this package:  mask == True  -> pixel was MEASURED.
Rows are the slow-scan axis (one row = one scan line), columns the fast axis.

Line-oriented patterns are the physically relevant ones for SPM / SICM / STEM
(the tip / probe skips whole lines or parts of lines); pixel-wise patterns are
kept for comparison with the original BPFA-TEM benchmark.
"""
from __future__ import annotations
import numpy as np

KINDS = (
    "random_lines",     # random subset of scan lines skipped
    "regular_lines",    # every k-th line kept (k may be fractional -> dithered)
    "pixel_runs",       # random runs of consecutive pixels along the fast axis
    "random_pixels",    # Bernoulli pixel sampling
    "jittered",         # blue-noise like jittered grid (from BPFA-TEM)
    "blocks",           # damaged rectangular regions (tip crash, beam blanking ...)
)


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def lines_to_mask(shape, measured_rows):
    """Full-width line mask from a list/array of measured row indices or a bool vector."""
    h, w = shape
    rows = np.asarray(measured_rows)
    if rows.dtype == bool:
        keep = rows
    else:
        keep = np.zeros(h, dtype=bool)
        keep[rows.astype(int)] = True
    return np.repeat(keep[:, None], w, axis=1)


def random_lines(shape, missing, rng, keep_edges=True):
    h, _ = shape
    n_keep = int(round((1 - missing) * h))
    keep = np.zeros(h, dtype=bool)
    forced = [0, h - 1] if keep_edges and n_keep >= 2 else []
    keep[forced] = True
    pool = np.setdiff1d(np.arange(h), forced)
    keep[rng.choice(pool, size=max(0, n_keep - len(forced)), replace=False)] = True
    return lines_to_mask(shape, keep)


def regular_lines(shape, missing, rng, keep_edges=True):
    """Keep lines on a regular grid with spacing 1/(1-missing) (dithered when fractional)."""
    h, _ = shape
    frac = max(1e-6, 1.0 - missing)
    phase = rng.random()
    pos = np.floor((np.arange(h) * frac + phase)).astype(int)
    keep = np.r_[True, pos[1:] != pos[:-1]]
    if keep_edges:
        keep[0] = keep[-1] = True
    # exact budget correction
    n_keep = int(round(frac * h))
    idx = np.flatnonzero(keep)
    if len(idx) > n_keep:
        drop = rng.choice(idx[1:-1], size=len(idx) - n_keep, replace=False)
        keep[drop] = False
    return lines_to_mask(shape, keep)


def pixel_runs(shape, missing, rng, mean_run=24):
    """Random runs of missing pixels along the fast axis (partial-line dropouts)."""
    h, w = shape
    mask = np.ones(shape, dtype=bool)
    target = missing * h * w
    removed = 0
    while removed < target:
        y = int(rng.integers(0, h))
        L = int(max(2, rng.exponential(mean_run)))
        x0 = int(rng.integers(0, w))
        seg = mask[y, x0:x0 + L]
        removed += int(seg.sum())
        seg[:] = False
    return mask


def random_pixels(shape, missing, rng):
    return rng.random(shape) >= missing


def jittered(shape, missing, rng):
    h, w = shape
    n_target = max(1, int(round((1.0 - missing) * h * w)))
    cell = max(1, int(np.sqrt((h * w) / n_target)))
    mask = np.zeros(shape, dtype=bool)
    oy, ox = int(rng.integers(0, cell)), int(rng.integers(0, cell))
    for y0 in range(oy, h, cell):
        for x0 in range(ox, w, cell):
            mask[int(rng.integers(y0, min(y0 + cell, h))),
                 int(rng.integers(x0, min(x0 + cell, w)))] = True
    cur = int(mask.sum())
    if cur < n_target:
        cand = np.flatnonzero(~mask.ravel())
        mask.ravel()[rng.choice(cand, n_target - cur, replace=False)] = True
    elif cur > n_target:
        cand = np.flatnonzero(mask.ravel())
        mask.ravel()[rng.choice(cand, cur - n_target, replace=False)] = False
    return mask


def blocks(shape, missing, rng, min_size=8, max_size=48):
    h, w = shape
    mask = np.ones(shape, dtype=bool)
    while (~mask).mean() < missing:
        bh = int(rng.integers(min_size, max_size + 1))
        bw = int(rng.integers(min_size, max_size * 2 + 1))
        y, x = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
        mask[y:y + bh, x:x + bw] = False
    return mask


def make_mask(shape, kind, missing, seed=None, **kw):
    rng = _rng(seed)
    fns = dict(random_lines=random_lines, regular_lines=regular_lines,
               pixel_runs=pixel_runs, random_pixels=random_pixels,
               jittered=jittered, blocks=blocks)
    if kind not in fns:
        raise ValueError(f"unknown mask kind {kind!r}; choose from {KINDS}")
    return fns[kind](tuple(shape), float(missing), rng, **kw)


def is_line_mask(mask, tol=0.98):
    """True when (almost) every row is either fully measured or fully skipped."""
    m = np.asarray(mask, bool)
    rf = m.mean(axis=1)
    return float(np.mean((rf > tol) | (rf < 1 - tol))) > 0.98


def max_gap(mask):
    """Largest distance (px) from a missing pixel to the nearest measured pixel."""
    from scipy.ndimage import distance_transform_edt
    m = np.asarray(mask, bool)
    if m.all():
        return 0.0
    return float(distance_transform_edt(~m).max())
