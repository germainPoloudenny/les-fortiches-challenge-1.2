"""
Closed-loop acquisition simulators (offline, ground truth used ONLY for scoring).

* adaptive_line_scan : within ONE frame, start from a sparse regular set of lines
  and add the lines with the largest posterior variance until the predicted
  RMSE (calibrated std, no ground truth) falls below a target
  -> "best reconstruction from the fewest scanned lines".
* simulate_sequence  : over a TIME SERIES, plan which lines to skip in frame t+1
  from frames <= t and their uncertainty, scan, reconstruct with the temporal
  prior, and score.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr
from .masks import lines_to_mask, regular_lines
from .reconstruct import reconstruct
from .temporal import SequenceModel, plan_skips, baseline_plan
from .metrics import evaluate


def adaptive_line_scan(gt, modality="auto", start_frac=0.2, batch_lines=8,
                       target_rmse=None, max_frac=0.9, n_samples=8, seed=0, verbose=False):
    H, W = gt.shape
    rng = np.random.default_rng(seed)
    scan = regular_lines(gt.shape, 1 - start_frac, rng)[:, 0]
    hist = []
    scale = None
    while True:
        mask = lines_to_mask(gt.shape, scan)
        # calibrate once (GT-free hold-out), then keep the scale fixed so the
        # predicted-RMSE stopping curve is monotone and cheap
        out = reconstruct(gt, mask, modality=modality, n_samples=n_samples, seed=seed,
                          calibrator=scale)
        scale = out["info"]["std_scale"]
        pred_rmse = float(np.sqrt(np.mean(out["std"] ** 2)))        # whole image, GT-free
        r = evaluate(gt, out["mean"], mask, out["std"], None, out["info"].get("modality", "spm"))
        hist.append(dict(scanned_frac=float(scan.mean()), predicted_rmse=pred_rmse,
                         true_rmse=float(np.sqrt(np.mean((out["mean"] - gt) ** 2))), **r))
        if verbose:
            print(f"  scanned={scan.mean():.2f} pred_rmse={pred_rmse:.4f} psnr_miss={r['psnr_missing']:.2f}")
        if (target_rmse is not None and pred_rmse <= target_rmse) or scan.mean() >= max_frac or scan.all():
            break
        score = np.sqrt(np.mean(out["std"] ** 2, 1))
        score[scan] = -np.inf
        for _ in range(batch_lines):           # greedy with neighbour suppression
            r_ = int(np.argmax(score))
            if not np.isfinite(score[r_]):
                break
            scan[r_] = True
            score[max(0, r_ - 1):r_ + 2] = -np.inf
    return dict(mask=mask, out=out, history=hist)


def simulate_sequence(frames, strategy="predictive", budget=0.5, modality="auto",
                      n_samples=8, temporal_prior=True, max_run=None, seed=0, full_first=True):
    """
    strategy: 'predictive' (ours) | 'regular' | 'random' | 'oracle' (uses GT change: upper bound)
    budget  : fraction of lines SKIPPED in frames t >= 1
    """
    T, H, W = frames.shape
    rng = np.random.default_rng(seed)
    model = SequenceModel((H, W))
    rows = []
    for t in range(T):
        gt = frames[t]
        if t == 0 and full_first:
            scan = np.ones(H, bool)
        elif strategy == "predictive":
            scan = model.plan(budget=budget, max_run=max_run)
        elif strategy == "oracle":
            pred = model.predict_frame()
            dif = np.zeros_like(gt)
            dif[1:-1] = gt[1:-1] - 0.5 * (gt[:-2] + gt[2:])
            risk = np.sqrt(np.mean((gt - pred) ** 2 + 0.5 * dif ** 2, 1))
            scan = plan_skips(risk, budget=budget, max_run=max_run)
        else:
            scan = baseline_plan(H, budget, strategy, rng)
        risk_used = model.last_risk if strategy == "predictive" and t > 0 else None
        mask = lines_to_mask((H, W), scan)
        prior = model.predict_frame() if (temporal_prior and t > 0) else None
        if scan.all():
            out = dict(mean=gt.copy(), std=np.zeros_like(gt), samples=None,
                       info=dict(modality=modality))
            r = {}
        else:
            out = reconstruct(gt, mask, modality=modality, prior=prior, n_samples=n_samples, seed=seed + t)
            r = evaluate(gt, out["mean"], mask, out["std"], out["samples"],
                         out["info"].get("modality", "spm") if modality == "auto" else modality)
            if risk_used is not None:
                sk = ~scan
                line_err = np.sqrt(np.mean((out["mean"] - gt)[sk] ** 2, 1))
                r["risk_err_spearman"] = float(spearmanr(risk_used[sk], line_err).statistic) \
                    if sk.sum() > 3 else float("nan")
        model.update(out["mean"], out["std"], mask)
        rows.append(dict(t=t, strategy=strategy, scanned_frac=float(scan.mean()),
                         temporal_prior=temporal_prior, **r))
    return rows, model
