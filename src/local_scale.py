"""Learn a local 90% interval for the fixed hybrid reconstruction."""

import argparse
import json
from pathlib import Path


def features(mean, linear, gp, std, mask):
    import numpy as np
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    if not mask.any() or mask.all() or (std[mask] <= 0).any():
        raise ValueError("invalid calibration input")
    smooth = (
        gaussian_filter(std, 2)[mask] / gaussian_filter(mask.astype(float), 2)[mask]
    )
    s = std[mask]
    disagreement = np.abs(gp - linear)[mask]
    slope = np.hypot(*np.gradient(mean))
    X = np.column_stack(
        [
            np.ones(s.size),
            np.log(smooth / s),
            np.log1p(disagreement / s),
            np.log1p(gaussian_filter(slope, 2)[mask] / s),
            np.log(distance_transform_edt(mask)[mask]),
        ]
    )
    if not np.isfinite(X).all():
        raise ValueError("invalid local features")
    return X


def fit(X, ratio):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    if not len(X) or not np.isfinite(ratio).all() or np.any(ratio < 0):
        raise ValueError("invalid training residuals")
    target = np.log(np.maximum(ratio, 1e-10))

    def loss(b):
        r = target - X @ b
        # Smooth pinball loss at the 90th percentile of log absolute errors.
        cost = (0.9 * r + 0.03 * np.logaddexp(0, -r / 0.03)).mean()
        gradient = X.T @ (expit(-r / 0.03) - 0.9) / len(r)
        return cost, gradient

    res = minimize(
        loss,
        np.zeros(X.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-5, 5)] + [(-2, 2)] * (X.shape[1] - 1),
    )
    if not res.success:
        raise RuntimeError(res.message)
    coef = res.x
    q = np.quantile(ratio / np.exp(X @ coef), 0.90)
    if not np.isfinite(q) or q <= 0:
        raise ValueError("degenerate scale")
    coef[0] += np.log(q / 1.645)
    return coef.tolist()


def apply_local(mean, linear, gp, std, mask, coef):
    import numpy as np

    coef = np.asarray(coef, float)
    if coef.shape != (5,) or not np.isfinite(coef).all():
        raise ValueError("invalid local coefficients")
    result = np.zeros_like(std, dtype=float)
    result[mask] = std[mask] * np.exp(features(mean, linear, gp, std, mask) @ coef)
    if not np.isfinite(result).all() or (result[mask] <= 0).any():
        raise ValueError("invalid local uncertainty")
    return result


def run(images, pilot, fresh, model_path, out):
    import numpy as np
    import pandas as pd
    from hybrid import cases, combine, fit_pattern
    from sicm import inventory, SPECS
    from extend_sicm import extension
    from evaluate import compute_metrics

    original = inventory(images)[1]
    model = json.loads(model_path.read_text())
    out.mkdir(parents=True, exist_ok=False)
    train = {k: [] for k in SPECS}
    for _, k, gt, m, linear, gp, std in cases(
        images, pilot, original, 1200, "calibration"
    ):
        mean, base = combine(linear, gp, std, model[k])
        X = features(mean, linear, gp, base, m)
        train[k].append(
            (X, np.abs(gt[m] - mean[m]) / base[m], (gt[m], linear[m], gp[m], std[m]))
        )
    for k, data in train.items():
        ref = fit_pattern([r[2] for r in data])
        if ref != model[k]:
            raise ValueError(f"model differs from pilot fit: {k}")
        model[k]["local"] = fit(
            np.concatenate([r[0] for r in data]), np.concatenate([r[1] for r in data])
        )
    del train
    (out / "local.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    rows = []
    for split, folder, selection, seed in [
        ("test", pilot, original, 1200),
        ("fresh", fresh, dict.fromkeys(extension(images, fresh=True), "fresh"), 1800),
    ]:
        for name, k, gt, m, linear, gp, std in cases(
            images, folder, selection, seed, split
        ):
            mean, base = combine(linear, gp, std, model[k])
            local = apply_local(mean, linear, gp, base, m, model[k]["local"])
            for method, s in [("hybrid", base), ("local", local)]:
                metrics = compute_metrics(gt, mean, m, s)
                width = 2 * 1.645 * s[m]
                err = np.abs(gt[m] - mean[m])
                score = width + 20 * np.maximum(err - width / 2, 0)
                rows.append(
                    dict(
                        name=name,
                        pattern=k,
                        split=split,
                        method=method,
                        coverage_gap=abs(metrics["coverage_90"] - 0.9),
                        width=width.mean(),
                        interval_score=score.mean(),
                        **metrics,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    for keys, file in [
        (["split", "method"], "average"),
        (["split", "pattern", "method"], "patterns"),
    ]:
        table = df.groupby(keys).mean(numeric_only=True)
        table.insert(0, "cases", df.groupby(keys).size())
        table.to_csv(out / (file + ".csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("images", "pilot", "fresh", "model", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.images, a.pilot, a.fresh, a.model, a.output)
