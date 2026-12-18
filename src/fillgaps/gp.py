"""
Spectral Gaussian-process inpainting with posterior sampling.

Model (per image, no training data needed -> generalises to unseen samples):

    y(x) = mu(x) + a(x) * [ f(x) + eps(x) ]     at measured pixels x in O
    f ~ GP(0, C)   stationary, C estimated FROM THE MEASURED PIXELS ONLY
    eps ~ N(0, nugget)                         (detector / tip noise)

  * mu   : prior mean = smooth trend (+ lattice template for STEM,
           + motion-compensated previous frame for time series).
  * a(x) : local amplitude (non-stationary envelope), estimated from the
           measured residual energy -> uncertainty grows where the sample
           is rough or changing.
  * C    : masked auto-covariance  C(h) = sum r r' m m' / sum m m'
           (unbiased for any mask, incl. line skipping), tapered to radius R,
           projected to a valid PSD spectrum.

Posterior mean and "perturb-then-krige" conditional samples are obtained by
solving (P C P^T + nugget I) w = b with a batched conjugate gradient whose
mat-vec is an FFT convolution: O(N log N) per iteration, all samples at once.
Measured pixels are re-imposed exactly afterwards (hard data constraint).
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy import fft as sfft
from scipy.ndimage import distance_transform_edt

F32 = np.float32


def normconv(values, weights, sigma):
    """Gaussian normalized convolution (fast fill / local mean). Returns (est, support)."""
    w = weights.astype(F32)
    num = cv2.GaussianBlur((values * w).astype(F32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(w, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return num / np.maximum(den, 1e-6), den


def robust_trend(y, mask, sigma):
    """Large-scale trend from measured pixels; robust to big holes (multi-scale fallback)."""
    est, den = normconv(y, mask, sigma)
    s = sigma
    while (den < 1e-3).any() and s < 4 * max(y.shape):
        s *= 2
        e2, d2 = normconv(y, mask, s)
        bad = den < 1e-3
        est[bad], den[bad] = e2[bad], d2[bad]
    return est


# --------------------------------------------------------------- covariance
class SpectralCovariance:
    """Stationary covariance with compact support R, applied by FFT on an (H+R, W+R) torus."""

    def __init__(self, shape, kernel):
        self.shape = tuple(shape)
        R = kernel.shape[0] // 2
        self.R = R
        H, W = self.shape
        self.P = (sfft.next_fast_len(H + R + 1), sfft.next_fast_len(W + R + 1))
        c = np.zeros(self.P, np.float64)
        dy, dx = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1), indexing="ij")
        c[dy % self.P[0], dx % self.P[1]] = kernel
        S = sfft.rfft2(c).real
        self.S = np.maximum(S, 0).astype(F32)          # PSD projection
        self.sqrtS = np.sqrt(self.S)
        self.c0 = float(sfft.irfft2(self.S, s=self.P)[0, 0])

    def matvec(self, v):
        H, W = self.shape
        V = sfft.rfft2(v, s=self.P, axes=(-2, -1), workers=2)
        return sfft.irfft2(V * self.S, s=self.P, axes=(-2, -1), workers=2)[..., :H, :W].astype(F32)

    def solve_circulant(self, v, shift, scale=1.0):
        """(scale*C + shift I)^-1 v on the torus (used as CG preconditioner)."""
        H, W = self.shape
        V = sfft.rfft2(v, s=self.P, axes=(-2, -1), workers=2)
        return sfft.irfft2(V / (scale * self.S + shift), s=self.P, axes=(-2, -1),
                           workers=2)[..., :H, :W].astype(F32)

    def sample(self, n, rng):
        H, W = self.shape
        wn = rng.standard_normal((n,) + self.P).astype(F32)
        Z = sfft.rfft2(wn, axes=(-2, -1), workers=2) * self.sqrtS
        return sfft.irfft2(Z, s=self.P, axes=(-2, -1), workers=2)[..., :H, :W].astype(F32)


def estimate_covariance(resid, mask, R, nugget_floor=2e-3, min_pairs=30):
    """
    Masked empirical auto-covariance of `resid` on measured pixels, lags |dy|,|dx| <= R.
    Lags never observed (e.g. odd vertical lags under 'every 2nd line') are filled by
    interpolation along the slow axis. Returns (smooth kernel, nugget).
    """
    H, W = resid.shape
    P = (sfft.next_fast_len(H + R + 1), sfft.next_fast_len(W + R + 1))
    m = mask.astype(np.float64)
    r = np.where(mask, resid, 0).astype(np.float64)
    num = sfft.irfft2(np.abs(sfft.rfft2(r, s=P)) ** 2, s=P)
    cnt = sfft.irfft2(np.abs(sfft.rfft2(m, s=P)) ** 2, s=P)
    iy, ix = np.arange(-R, R + 1) % P[0], np.arange(-R, R + 1) % P[1]
    num, cnt = num[np.ix_(iy, ix)], cnt[np.ix_(iy, ix)]
    valid = cnt > max(min_pairs, 0.03 * cnt[R, R])   # lags seen by too few pairs = unreliable
    C = np.where(valid, num / np.maximum(cnt, 1e-9), np.nan)
    c0 = C[R, R]
    # nugget = jump at lag 0 (white noise), extrapolated from the two nearest lags
    # (done BEFORE filling unobserved lags so the noise does not leak into them)
    nb = []
    for (a, b) in (((0, 1), (0, 2)), ((1, 0), (2, 0))):
        if valid[R + a[0], R + a[1]] and valid[R + b[0], R + b[1]]:
            nb.append(2 * C[R + a[0], R + a[1]] - C[R + b[0], R + b[1]])
    c0s = min(c0, max(nb)) if nb else c0
    nug = max(c0 - c0s, nugget_floor * c0)
    C[R, R] = c0 - nug
    lag = np.arange(-R, R + 1)
    from scipy.interpolate import CubicSpline
    for j in range(C.shape[1]):              # fill unobserved slow-axis lags
        v = np.isfinite(C[:, j])
        if v.sum() >= 4:                     # smooth (concave at 0) interpolation;
            C[~v, j] = CubicSpline(lag[v], C[v, j])(lag[~v])   # linear would add fake HF power
        elif v.sum() >= 2:
            C[~v, j] = np.interp(lag[~v], lag[v], C[v, j])
    for i in range(C.shape[0]):              # then along the fast axis if needed
        v = np.isfinite(C[i])
        if 2 <= v.sum() < C.shape[1]:
            C[i, ~v] = np.interp(lag[~v], lag[v], C[i, v])
    C = np.nan_to_num(C, nan=0.0)
    C = 0.5 * (C + C[::-1, ::-1])
    rr = np.hypot(*np.meshgrid(lag, lag, indexing="ij")) / (R + 0.5)
    taper = 0.5 * (1 + np.cos(np.pi * np.clip(rr, 0, 1)))   # smooth taper keeps the spectrum ~PSD
    return (C * taper).astype(np.float64), float(nug)


# ----------------------------------------------------------------------- CG
def batched_cg(apply_A, B, tol=1e-3, maxiter=400, precond=None):
    """Solve A X_i = B_i for a batch of right-hand sides (leading axis), optional PCG."""
    M = precond or (lambda v: v)
    X = np.zeros_like(B)
    R = B.copy()
    Zr = M(R)
    Pd = Zr.copy()
    ax = tuple(range(1, B.ndim))
    rs = np.sum(R * Zr, axis=ax, dtype=np.float64)
    bn = np.sqrt(np.maximum(np.sum(B * B, axis=ax, dtype=np.float64), 1e-30))
    it = 0
    for it in range(1, maxiter + 1):
        Ap = apply_A(Pd)
        denom = np.sum(Pd * Ap, axis=ax, dtype=np.float64)
        alpha = (rs / np.maximum(denom, 1e-30)).astype(F32)
        sh = (-1,) + (1,) * (B.ndim - 1)
        X += alpha.reshape(sh) * Pd
        R -= alpha.reshape(sh) * Ap
        if np.all(np.sqrt(np.sum(R * R, axis=ax, dtype=np.float64)) <= tol * bn):
            break
        Zr = M(R)
        rs_new = np.sum(R * Zr, axis=ax, dtype=np.float64)
        beta = (rs_new / np.maximum(rs, 1e-30)).astype(F32)
        Pd = Zr + beta.reshape(sh) * Pd
        rs = rs_new
    return X, it


# ------------------------------------------------------------------- GP core
def choose_radius(mask, R=None):
    if R is not None:
        return int(R)
    g = float(distance_transform_edt(~mask).max()) if (~mask).any() else 1.0
    return int(np.clip(3 * g + 8, 16, 64))


def gp_inpaint(y, mask, prior_mean, n_samples=16, R=None, amp_sigma=None, rng=0,
               nugget_floor=2e-3, tol=1e-3, maxiter=400, add_noise=True, use_precond=True, nugget_scale=1.0):
    """
    Posterior of the image given measured pixels.
    Returns dict(mean, std, samples, info).  Measured pixels are exact in all outputs.
    """
    rng = np.random.default_rng(rng)
    y = np.asarray(y, F32)
    mask = np.asarray(mask, bool)
    mu = np.asarray(prior_mean, F32)
    R = choose_radius(mask, R)
    resid = np.where(mask, y - mu, 0).astype(F32)

    # non-stationary amplitude envelope a(x)
    gvar = float(np.mean(resid[mask] ** 2)) + 1e-12
    if amp_sigma == 0:            # stationary model
        a = np.full(y.shape, np.sqrt(gvar), F32)
    else:
        amp_sigma = amp_sigma or max(4.0, R / 2)
        e2 = robust_trend(resid ** 2, mask, amp_sigma)
        a = np.sqrt(np.maximum(e2, 0.05 * gvar)).astype(F32)
    rn = np.where(mask, resid / a, 0).astype(F32)

    kern, nug = estimate_covariance(rn, mask, R, nugget_floor=nugget_floor)
    if nugget_scale != 1.0:       # move variance between signal and noise
        R0 = kern.shape[0] // 2
        kern[R0, R0] += nug * (1 - nugget_scale)
        nug *= nugget_scale
    cov = SpectralCovariance(y.shape, kern)
    m = mask.astype(F32)

    def apply_A(V):
        return cov.matvec(V) * m + nug * V

    # right-hand sides: [posterior mean] + [perturbed data for each sample]
    Z = cov.sample(n_samples, rng) if n_samples else np.zeros((0,) + y.shape, F32)
    eps = np.sqrt(nug) * rng.standard_normal(Z.shape).astype(F32)
    B = np.concatenate([rn[None], (rn[None] - Z - eps) * m], 0)
    rho = float(m.mean())
    precond = (lambda V: cov.solve_circulant(V, nug, rho) * m) if use_precond else None
    X, n_it = batched_cg(apply_A, B, tol=tol, maxiter=maxiter, precond=precond)
    KX = cov.matvec(X)
    f_mean = KX[0]
    f_samp = Z + KX[1:]
    if add_noise and n_samples:   # posterior predictive (includes measurement noise)
        f_samp = f_samp + np.sqrt(nug) * rng.standard_normal(f_samp.shape).astype(F32)

    mean = mu + a * f_mean
    samples = mu[None] + a[None] * f_samp
    if n_samples >= 2:
        std = samples.std(0, ddof=1)
    else:
        std = np.full_like(mean, np.sqrt(cov.c0 + nug)) * a
    mean[mask] = y[mask]
    samples[:, mask] = y[mask]
    std[mask] = 0.0
    info = dict(R=R, nugget=nug, cg_iters=n_it, prior_var=cov.c0,
                noise_std_est=float(np.sqrt(nug) * np.median(a)))
    return dict(mean=mean, std=std.astype(F32), samples=samples, info=info)
