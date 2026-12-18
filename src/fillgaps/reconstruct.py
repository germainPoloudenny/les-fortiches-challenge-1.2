"""
High-level probabilistic reconstruction API.

    out = reconstruct(image_with_gaps, mask, modality="stem", n_samples=16)
    out["mean"], out["std"], out["samples"], out["lo"], out["hi"], out["confidence"]

Methods
  gp        : spectral GP + modality-specific prior mean (default, training-free)
  linear    : 1-D interpolation along the slow axis (classic line-fill baseline)
  normconv  : Gaussian normalized convolution baseline
  bpfa      : Beta-Process Factor Analysis dictionary (ported from BPFA-TEM,
              needs a trained state, see fillgaps.bpfa_api)
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.special import erfinv
from .gp import gp_inpaint, robust_trend, normconv, F32
from .lattice import lattice_prior, validated_lattice
from .masks import is_line_mask
from .metrics import confidence_from_std


def linear_fill(y, mask):
    """Per-column linear interpolation over measured pixels (slow axis)."""
    out = np.array(y, F32, copy=True)
    rows = np.arange(y.shape[0])
    fb, _ = normconv(np.where(mask, y, 0), mask, 2.0)
    for j in range(y.shape[1]):
        m = mask[:, j]
        if m.sum() >= 2:
            out[~m, j] = np.interp(rows[~m], rows[m], y[m, j])
        else:
            out[~m, j] = fb[~m, j]
    return out


def build_prior_mean(y, mask, modality, prior=None, trend_sigma=None, beta_sigma=16.0, prior_smooth=1.0):
    """
    Prior mean = smooth trend
               + beta(x) * detail of the motion-compensated previous frame   (time series)
               + alpha(x) * unit-cell motif                                   (STEM)
    beta(x) is a local least-squares shrinkage fitted on MEASURED pixels only, so a
    noisy / outdated / deformed previous frame is trusted only where it predicts the
    new data (empirical Bayes); objects that moved or changed get beta -> 0.
    """
    info = {}
    ts = trend_sigma or max(8.0, min(y.shape) / 16)
    trend = robust_trend(y, mask, ts)
    mu = trend
    if prior is not None:
        p = cv2.GaussianBlur(np.asarray(prior, F32), (0, 0), prior_smooth)   # drop old-frame noise
        dp = p - normconv(p, np.ones_like(mask), ts)[0]
        ry = np.where(mask, y - trend, 0)
        num, _ = normconv(ry * dp, mask, beta_sigma)
        den, _ = normconv(dp * dp, mask, beta_sigma)
        beta = np.clip(num / np.maximum(den, 1e-8), 0.0, 1.2).astype(F32)
        mu = trend + beta * dp
        info["temporal_beta_mean"] = float(beta.mean())
    if modality in ("stem", "auto", "stem_cv"):
        if modality == "stem_cv":
            if prior is not None:
                raise ValueError("stem_cv requires a single image without a temporal prior")
            add, linfo = validated_lattice(y, mask, trend)
        else:
            add, linfo = lattice_prior(y, mask, mu)
        info["lattice"] = linfo
        if modality == "stem_cv":
            info["modality"] = modality
        if linfo.get("lattice"):
            mu = mu + add
            info["modality"] = "stem_cv" if modality == "stem_cv" else "stem"
        elif modality == "auto":
            info["modality"] = "spm"
    else:
        info["modality"] = modality
    return mu.astype(F32), info


def _holdout_mask(mask, frac, rng):
    """Hide a fraction of measured data with the SAME structure as the mask (lines or pixels)."""
    m = mask.copy()
    if is_line_mask(mask):
        rows = np.flatnonzero(mask.mean(1) > 0.5)
        rows = rows[(rows > 0) & (rows < mask.shape[0] - 1)]
        hide = rng.choice(rows, size=max(1, int(frac * len(rows))), replace=False)
        m[hide] = False
    else:
        idx = np.flatnonzero(mask.ravel())
        m.ravel()[rng.choice(idx, size=max(1, int(frac * idx.size)), replace=False)] = False
    return m


def self_calibrate(y, mask, modality, prior=None, frac=0.12, n_samples=8, seed=123, **gp_kw):
    """
    Ground-truth-free calibration: hide part of the MEASURED data, reconstruct it,
    and fit the std scale s such that the hidden-pixel z-scores have unit variance.
    """
    rng = np.random.default_rng(seed)
    m2 = _holdout_mask(mask, frac, rng)
    held = mask & ~m2
    if held.sum() < 50:
        return 1.0
    mu, _ = build_prior_mean(y, m2, modality, prior)
    o = gp_inpaint(y, m2, mu, n_samples=n_samples, rng=seed, **gp_kw)
    z = np.abs((y - o["mean"])[held] / np.maximum(o["std"][held], 1e-6))
    # quantile matching (robust to rare unpredictable outliers such as vacancies):
    # choose s so that the central 50/68/90/95 % intervals have the right coverage
    ps = np.array([0.5, 0.6827, 0.9, 0.95])
    s = np.mean(np.quantile(z, ps) / (np.sqrt(2) * erfinv(ps)))
    return float(np.clip(s, 0.3, 5.0))


def reconstruct(y, mask, modality="auto", method="gp", n_samples=16, prior=None,
                calibrate="self", calibrator=None, interval=0.90, conf_tol=0.05,
                seed=0, bpfa_state=None, **gp_kw):
    """
    y        : 2-D image in [0,1]; values at unmeasured pixels are ignored (zeroed here)
    mask     : bool, True = measured
    modality : 'spm' | 'sicm' | 'stem' | 'auto'
    prior    : optional predicted frame (from previous frames) used as prior mean
    calibrate: 'self' (hold-out on measured data), 'none', or pass `calibrator`
               (scalar or object with .scale(std) fitted on validation data)
    """
    mask = np.asarray(mask, bool)
    y = np.where(mask, np.asarray(y, F32), 0).astype(F32)     # anti-leakage
    info = dict(method=method)

    if method in ("linear", "normconv"):
        mean = linear_fill(y, mask) if method == "linear" else normconv(y, mask, 1.5)[0]
        mean[mask] = y[mask]
        return dict(mean=mean, std=None, samples=None, info=info)

    if method == "bpfa":
        from .bpfa_api import bpfa_reconstruct
        out = bpfa_reconstruct(y, mask, bpfa_state, n_samples=n_samples, seed=seed)
        out["info"] = {**info, **out.get("info", {})}
    else:
        mu, pinfo = build_prior_mean(y, mask, modality, prior)
        info.update(pinfo)
        out = gp_inpaint(y, mask, mu, n_samples=n_samples, rng=seed, **gp_kw)
        info.update(out["info"])
        out["info"] = info
        out["prior_mean"] = mu

    # ---- uncertainty calibration
    s = 1.0
    if calibrator is not None:
        s = calibrator if np.isscalar(calibrator) else None
        if s is None:
            out["std"] = calibrator.scale(out["std"]).astype(F32)
            s = 1.0
    elif calibrate == "self" and method == "gp":
        s = self_calibrate(y, mask, info.get("modality", modality), prior, **gp_kw)
    if s != 1.0:
        out["std"] = out["std"] * F32(s)
        out["samples"] = out["mean"][None] + F32(s) * (out["samples"] - out["mean"][None])
    out["info"]["std_scale"] = float(s)

    k = np.sqrt(2) * erfinv(interval)
    out["lo"] = np.clip(out["mean"] - k * out["std"], 0, 1)
    out["hi"] = np.clip(out["mean"] + k * out["std"], 0, 1)
    out["confidence"] = confidence_from_std(out["std"], conf_tol)
    out["confidence"][mask] = 1.0
    out["mask"] = mask
    return out


class ScaleCalibrator:
    """Validation-set calibrator: piecewise-linear map std -> RMS error (isotonic-ish)."""

    def __init__(self, n_bins=15):
        self.n_bins = n_bins
        self.x = self.y = None

    def fit(self, stds, errors):
        u = np.concatenate([np.ravel(s) for s in stds])
        e = np.concatenate([np.ravel(x) for x in errors])
        edges = np.unique(np.quantile(u, np.linspace(0, 1, self.n_bins + 1)))
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (u >= lo) & (u <= hi)
            if sel.sum() > 20:
                xs.append(np.median(u[sel]))
                ys.append(np.sqrt(np.mean(e[sel] ** 2)))
        self.x, self.y = np.array(xs), np.maximum.accumulate(np.array(ys))  # monotone
        return self

    def scale(self, std):
        return np.interp(std, self.x, self.y, left=self.y[0], right=self.y[-1]) * (std > 0)
