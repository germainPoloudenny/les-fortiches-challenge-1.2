"""
Evaluation: accuracy on missing pixels, uncertainty calibration and physical
plausibility (SPM texture statistics, STEM lattice preservation).

All "missing" metrics are computed ONLY on pixels that were not measured.
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf, erfinv
from scipy.stats import spearmanr, wasserstein_distance
from skimage.metrics import structural_similarity

_EPS = 1e-12


def _sel(gt, pred, mask):
    gt = np.asarray(gt, np.float64)
    pred = np.asarray(pred, np.float64)
    if mask is None:
        return gt.ravel(), pred.ravel()
    return gt[mask], pred[mask]


def mse(gt, pred, mask=None):
    a, b = _sel(gt, pred, mask)
    return float(np.mean((a - b) ** 2))


def mae(gt, pred, mask=None):
    a, b = _sel(gt, pred, mask)
    return float(np.mean(np.abs(a - b)))


def psnr(gt, pred, mask=None, data_range=1.0):
    m = mse(gt, pred, mask)
    return float("inf") if m <= _EPS else float(10 * np.log10(data_range ** 2 / m))


def pearson(gt, pred, mask=None):
    a, b = _sel(gt, pred, mask)
    if a.size < 2 or a.std() < _EPS or b.std() < _EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ssim(gt, pred, mask=None, data_range=1.0):
    """SSIM map over the full image, averaged on `mask` (same as BPFA-TEM)."""
    s, smap = structural_similarity(np.asarray(gt, np.float32), np.asarray(pred, np.float32),
                                    data_range=data_range, full=True)
    if mask is None:
        return float(s)
    v = smap[mask]
    return float(v.mean()) if v.size else float("nan")


def fourier_error(gt, pred):
    fg = np.abs(np.fft.fft2(gt))
    fp = np.abs(np.fft.fft2(pred))
    return float(np.linalg.norm(fg - fp) / (np.linalg.norm(fg) + _EPS))


# ----------------------------------------------------------------- calibration
def calibration_metrics(gt, mean, std, missing, levels=(0.5, 0.68, 0.9, 0.95), samples=None):
    """
    Gaussian-predictive calibration on missing pixels.
      coverage_p : fraction of GT inside the central p-interval  (ideal = p)
      calib_err  : mean |coverage(p) - p| over p in 5..95 %      (ideal = 0)
      z_std      : std of (gt-mean)/std                           (ideal = 1)
      nll        : Gaussian negative log-likelihood (lower = better)
      spearman   : rank corr. between predicted std and |error|   (>0 = informative)
    If posterior samples are given, sample-quantile coverage is reported too.
    """
    e = (np.asarray(gt, np.float64) - mean)[missing]
    s = np.maximum(np.asarray(std, np.float64)[missing], 1e-6)
    z = e / s
    out = {}
    for p in levels:
        k = np.sqrt(2) * erfinv(p)
        out[f"coverage_{int(round(p * 100))}"] = float(np.mean(np.abs(z) <= k))
    grid = np.linspace(0.05, 0.95, 19)
    cov = [np.mean(np.abs(z) <= np.sqrt(2) * erfinv(p)) for p in grid]
    out["calib_err"] = float(np.mean(np.abs(np.array(cov) - grid)))
    out["z_std"] = float(np.std(z))
    out["nll"] = float(np.mean(0.5 * z ** 2 + np.log(s) + 0.5 * np.log(2 * np.pi)))
    idx = np.random.default_rng(0).choice(e.size, size=min(e.size, 50000), replace=False)
    out["spearman_std_err"] = float(spearmanr(s[idx], np.abs(e[idx])).statistic)
    out["mean_std"] = float(s.mean())
    if samples is not None and len(samples) >= 8:
        lo, hi = np.quantile(samples, [0.05, 0.95], axis=0)
        g = np.asarray(gt)[missing]
        out["sample_cov_90"] = float(np.mean((g >= lo[missing]) & (g <= hi[missing])))
    return out


def reliability_curve(gt, mean, std, missing, n=19):
    grid = np.linspace(0.05, 0.95, n)
    z = ((np.asarray(gt) - mean) / np.maximum(std, 1e-6))[missing]
    return grid, np.array([np.mean(np.abs(z) <= np.sqrt(2) * erfinv(p)) for p in grid])


def confidence_from_std(std, tol=0.05):
    """P(|error| < tol) under the calibrated Gaussian predictive -> [0,1] map."""
    return erf(tol / (np.sqrt(2) * np.maximum(std, 1e-9))).astype(np.float32)


# ------------------------------------------------------------- plausibility
def radial_psd(img):
    img = np.asarray(img, np.float64)
    img = (img - img.mean()) * np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
    p = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
    h, w = img.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    prof = np.bincount(r.ravel(), p.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return prof[: min(h, w) // 2]


def psd_log_distance(gt, pred):
    """RMS of log10 PSD ratio over radial frequencies (0 = identical texture statistics)."""
    a, b = radial_psd(gt)[1:], radial_psd(pred)[1:]
    return float(np.sqrt(np.mean(np.log10((b + _EPS) / (a + _EPS)) ** 2)))


def gradient_w1(gt, pred, missing):
    """Wasserstein-1 distance between gradient-magnitude distributions on missing pixels."""
    def gm(x):
        gy, gx = np.gradient(np.asarray(x, np.float64))
        return np.hypot(gy, gx)[missing]
    return float(wasserstein_distance(gm(gt), gm(pred)))


def bragg_peaks(img, n=8, rmin=4):
    """Top-n Fourier peaks (half plane, away from DC) of a periodic image."""
    from scipy.ndimage import maximum_filter
    x = np.asarray(img, np.float64)
    x = (x - x.mean()) * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    F = np.fft.fftshift(np.fft.fft2(x))
    P = np.abs(F)
    h, w = P.shape
    yy, xx = np.indices(P.shape)
    P2 = P.copy()
    P2[np.hypot(yy - h // 2, xx - w // 2) < rmin] = 0
    P2[: h // 2] = 0                       # half plane (spectrum is Hermitian)
    loc = (P2 == maximum_filter(P2, 5)) & (P2 > 0)
    idx = np.flatnonzero(loc.ravel())
    idx = idx[np.argsort(P2.ravel()[idx])[::-1][:n]]
    return np.unravel_index(idx, P.shape)


def lattice_fidelity(gt, pred, n=8):
    """
    STEM lattice preservation: relative error of the complex Fourier coefficients
    of the GT's strongest Bragg peaks (amplitude AND phase = atom positions).
    0 = lattice perfectly preserved.
    """
    win = np.outer(np.hanning(gt.shape[0]), np.hanning(gt.shape[1]))
    Fg = np.fft.fftshift(np.fft.fft2((gt - gt.mean()) * win))
    Fp = np.fft.fftshift(np.fft.fft2((pred - pred.mean()) * win))
    iy, ix = bragg_peaks(gt, n)
    return float(np.sum(np.abs(Fp[iy, ix] - Fg[iy, ix])) / (np.sum(np.abs(Fg[iy, ix])) + _EPS))


# ------------------------------------------------------------------- bundle
def evaluate(gt, pred, mask, std=None, samples=None, modality="spm"):
    missing = ~np.asarray(mask, bool)
    r = {
        "missing_frac": float(missing.mean()),
        "mse_missing": mse(gt, pred, missing),
        "psnr_missing": psnr(gt, pred, missing),
        "ssim_missing": ssim(gt, pred, missing),
        "pearson_missing": pearson(gt, pred, missing),
        "mae_missing": mae(gt, pred, missing),
        "psnr_global": psnr(gt, pred),
        "ssim_global": ssim(gt, pred),
        "fourier_error": fourier_error(gt, pred),
        "psd_logdist": psd_log_distance(gt, pred),
        "grad_w1_missing": gradient_w1(gt, pred, missing),
    }
    if modality == "stem":
        r["lattice_err"] = lattice_fidelity(gt, pred)
    if samples is not None and len(samples):
        s0 = samples[0]
        r["psd_logdist_sample"] = psd_log_distance(gt, s0)
        r["grad_w1_sample"] = gradient_w1(gt, s0, missing)
        if modality == "stem":
            r["lattice_err_sample"] = lattice_fidelity(gt, s0)
    if std is not None and missing.any():
        r.update(calibration_metrics(gt, pred, std, missing, samples=samples))
    return r
