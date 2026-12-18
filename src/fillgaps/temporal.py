"""
Time series: motion-compensated temporal prior and NEXT-FRAME line-skip prediction.

For frame t+1 (not yet scanned) we predict, for every scan line r, the error we
would make if r were skipped and reconstructed:

    risk_r^2 = mean_x [ w_c * Chg^2 + w_u * Std^2 + w_d * Dif^2 ]  (+ staleness)

  Chg : what the motion model failed to explain between the last two frames
        (|R_t - warp(R_{t-1})|), moved forward with the estimated drift
        -> living samples: lines crossing moving / deforming objects
  Std : calibrated posterior std of the last reconstruction (warped)
        -> lines that were themselves poorly known
  Dif : vertical interpolation difficulty of the predicted frame
        |P - (P[r-1]+P[r+1])/2| -> edges parallel to the fast axis
  staleness : frames since the line was last measured x typical change rate
        -> guarantees every line is refreshed eventually (exploration)

Lines with the lowest risk are skipped (budget mode) or every line whose
predicted RMSE is below a tolerance (tolerance mode), never more than
`max_run` consecutive lines. The risk->RMSE scale is re-calibrated online
from the lines that were actually skipped.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation


def estimate_shift(reference, moving):
    """Sub-pixel (dy, dx) to apply to `moving` so that it matches `reference`."""
    s, _, _ = phase_cross_correlation(reference, moving, upsample_factor=20, normalization=None)
    return np.asarray(s, float)


def warp(img, s):
    return nd_shift(img, s, order=1, mode="nearest").astype(np.float32)


class SequenceModel:
    def __init__(self, shape, w_change=1.0, w_std=1.0, w_diff=0.5, w_age=0.5, ema=0.5):
        self.shape = shape
        self.recons, self.stds, self.masks = [], [], []
        self.velocity = np.zeros(2)
        self.age = np.zeros(shape[0])               # frames since each line was measured
        self.w = dict(c=w_change, u=w_std, d=w_diff, a=w_age)
        self.ema = ema
        self.risk_scale = 1.0                       # online-calibrated risk -> RMSE
        self.last_risk = None

    # ------------------------------------------------------------ bookkeeping
    def update(self, recon, std, mask):
        if self.recons:
            v = estimate_shift(recon, self.recons[-1])
            self.velocity = v if len(self.recons) == 1 else self.ema * v + (1 - self.ema) * self.velocity
        measured = np.asarray(mask, bool).mean(1) > 0.5
        self.age = np.where(measured, 0, self.age + 1)
        # online calibration of the risk scale from lines that were skipped
        if self.last_risk is not None and std is not None:
            skipped = ~measured
            if skipped.sum() >= 3:
                pred_rmse = np.sqrt(np.mean(std[skipped] ** 2, 1))       # model's own estimate
                ratio = np.median(pred_rmse / np.maximum(self.last_risk[skipped], 1e-6))
                self.risk_scale = 0.5 * self.risk_scale + 0.5 * float(np.clip(ratio, 0.2, 5))
        self.recons.append(np.asarray(recon, np.float32))
        self.stds.append(None if std is None else np.asarray(std, np.float32))
        self.masks.append(np.asarray(mask, bool))
        self.recons, self.stds, self.masks = self.recons[-3:], self.stds[-3:], self.masks[-3:]

    def predict_frame(self):
        """Constant-velocity, motion-compensated prediction of the next frame (temporal prior)."""
        if not self.recons:
            return None
        return warp(self.recons[-1], self.velocity)

    # ------------------------------------------------------------- line risk
    def line_risk(self):
        H, W = self.shape
        pred = self.predict_frame()
        if pred is None:
            return np.full(H, np.inf)
        terms = np.zeros((H, W), np.float32)
        if len(self.recons) >= 2:
            chg = np.abs(self.recons[-1] - warp(self.recons[-2], self.velocity))
            chg = gaussian_filter(warp(chg, self.velocity), 2.0)
            terms += self.w["c"] * chg ** 2
        if self.stds[-1] is not None:
            terms += self.w["u"] * warp(self.stds[-1], self.velocity) ** 2
        dif = np.zeros_like(pred)
        dif[1:-1] = pred[1:-1] - 0.5 * (pred[:-2] + pred[2:])
        terms += self.w["d"] * gaussian_filter(dif ** 2, (0.5, 2.0))
        risk = np.sqrt(terms.mean(1))
        rate = np.median(risk) + 1e-6
        risk = risk + self.w["a"] * rate * self.age / 4.0
        self.last_risk = risk
        return risk * self.risk_scale

    def plan(self, budget=None, tol=None, max_run=None):
        """Return bool vector: True = scan this line in the next frame."""
        return plan_skips(self.line_risk(), budget=budget, tol=tol, max_run=max_run)


def plan_skips(risk, budget=None, tol=None, max_run=None):
    """
    Optimal line-skip plan by dynamic programming (exact, O(H * K * max_run)).
      budget : fraction of lines to SKIP -> minimise sum(risk of skipped lines)
      tol    : skip every line worth skipping -> maximise sum(tol - risk) over skipped lines
      max_run: max consecutive skipped lines (None = shortest feasible for the budget)
    First and last lines are always scanned. Returns bool vector, True = scan.
    """
    risk = np.asarray(risk, float)
    H = len(risk)
    if not np.all(np.isfinite(risk)) or (budget is None and tol is None):
        return np.ones(H, bool)
    if max_run is None:   # shortest gaps compatible with the budget (gaps hurt super-linearly)
        max_run = 2 if budget is None else max(1, int(np.ceil(budget / max(1e-6, 1 - budget) - 0.1)))
    J = max_run + 1
    if budget is not None:
        K = min(int(round(budget * H)), H - 2)
        cl = risk
    else:
        K = H
        cl = risk - tol                      # negative = worth skipping
    INF = np.inf
    tables = np.full((H + 1, K + 1, J), INF)   # tables[r] = best cost after rows < r
    tables[0, 0, 0] = 0.0
    for r in range(H):
        c = tables[r]
        nx = np.full_like(c, INF)
        nx[:, 0] = c.min(1)                                  # scan row r
        if 0 < r < H - 1:                                    # skip row r
            nx[1:, 1:] = c[:-1, :-1] + cl[r]
        tables[r + 1] = nx
    last = tables[H]
    if budget is not None:
        feas = np.flatnonzero(np.isfinite(last.min(1)))
        k = K if K in feas else int(feas.max())
    else:
        k = int(np.argmin(last.min(1)))
    j = int(np.argmin(last[k]))
    scan = np.ones(H, bool)
    for r in range(H - 1, -1, -1):            # backtrack
        if j > 0:
            scan[r] = False
            k, j = k - 1, j - 1
        else:
            j = int(np.argmin(tables[r][k]))
    return scan


def baseline_plan(H, budget, kind, rng):
    from .masks import random_lines, regular_lines
    m = (regular_lines if kind == "regular" else random_lines)((H, 1), budget, rng)
    return m[:, 0]
