"""Fit on pilot calibration cases, then evaluate fixed weights on disjoint images."""

import argparse
import json
from pathlib import Path


def pattern_for(mask):
    import numpy as np

    if mask.ndim != 2 or mask.dtype != bool or not mask.any() or mask.all():
        raise ValueError("expected a nontrivial binary missing mask")
    if not (mask == mask[:, :1]).all():
        # The kit draws runs of 8..16 pixels, clipping the last at the edge.
        for row in mask:
            changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
            starts, ends = changes[::2], changes[1::2]
            gaps = starts[1:] - ends[:-1]
            if (
                not len(starts)
                or starts[0] > 16
                or len(row) - ends[-1] > 16
                or ((ends - starts) > 16).any()
                or (((ends - starts) < 8) & (ends < len(row))).any()
                or ((gaps < 8) | (gaps > 16)).any()
            ):
                raise ValueError("unsupported pixel-run geometry")
        return "runs"
    rows = mask[:, 0]
    for pct in (25, 50, 75):
        interval = 2 if pct == 50 else 4
        base = ~rows if pct == 75 else rows
        if any(
            np.array_equal(base, np.arange(len(rows)) % interval == i)
            for i in range(interval)
        ):
            return f"regular_{pct}"
        if rows.sum() == round(len(rows) * pct / 100):
            return f"random_{pct}"
    raise ValueError("unsupported missing row fraction")


def fit_pattern(records):
    import numpy as np
    from score_sicm import fit_scale

    # Image ranges cancel when comparing PSNRs for the same image.
    weights = np.linspace(0, 1, 21)
    losses = []
    for gt, linear, gp, std in records:
        residual = linear - gt
        delta = gp - linear
        losses.append([np.mean((residual + w * delta) ** 2) for w in weights])
    if not losses or not np.isfinite(losses).all():
        raise ValueError("missing or nonfinite calibration errors")
    w = float(
        weights[
            np.argmin(np.log(np.maximum(losses, np.finfo(float).tiny)).mean(axis=0))
        ]
    )

    def scale(a):
        return fit_scale(
            [
                np.abs(gt - (linear + a * (gp - linear))) / std
                for gt, linear, gp, std in records
            ]
        )

    return dict(weight=w, scale=scale(w), gp_scale=scale(1.0))


def combine(linear, gp, std, params):
    import math

    w, s = params["weight"], params["scale"]
    if not 0 <= w <= 1 or not math.isfinite(s) or s <= 0:
        raise ValueError("invalid mixture parameters")
    return linear + w * (gp - linear), std * s


def predict_hybrid(data, mask, model):
    from sicm import predict

    params = model[pattern_for(mask)]
    linear, _ = predict(data, mask, "linear")
    gp, std = predict(data, mask)
    mean, base = combine(linear, gp, std, params)
    if "local" in params:
        from local_scale import apply_local

        base = apply_local(mean, linear, gp, base, mask, params["local"])
    return mean, base


def cases(images, folder, selection, seed_start, split):
    import pandas as pd
    import numpy as np
    import hashlib
    import scar
    from sicm import SPECS, read_image

    df = pd.read_csv(folder / "cases.csv").set_index(
        ["name", "pattern"], verify_integrity=True
    )
    if set(df.index) != {(n, k) for n in selection for k in SPECS}:
        raise ValueError("case list does not match expected partition")
    for i, (name, part) in enumerate(selection.items()):
        if part != split:
            continue
        gt = read_image(images, name)
        for k in SPECS:
            row = df.loc[(name, k)]
            with np.load(folder / row.file) as saved:
                m, linear, gp, std = (
                    saved[f] for f in ("missing", "linear", "gp", "std")
                )
            expected = scar.make_mask(gt.shape, [SPECS[k]], seed=seed_start + i)
            if (
                row.split != part
                or row.seed != seed_start + i
                or not np.array_equal(m, expected)
                or row.mask_sha256 != hashlib.sha256(m).hexdigest()
                or row.missing != m.sum()
                or pattern_for(m) != k
                or any(
                    x.shape != gt.shape or not np.isfinite(x).all()
                    for x in (linear, gp, std)
                )
                or std[~m].any()
                or (std[m] <= 0).any()
                or any(not np.array_equal(x[~m], gt[~m]) for x in (linear, gp))
            ):
                raise ValueError((name, k))
            yield name, k, gt, m, linear, gp, std


def benchmark(images, pilot, extra, out):
    import numpy as np
    import pandas as pd
    from sicm import SPECS, inventory
    from extend_sicm import extension
    from evaluate import compute_metrics

    _, original = inventory(images)
    out.mkdir(parents=True, exist_ok=False)
    train = {k: [] for k in SPECS}
    for _, k, gt, m, linear, gp, std in cases(
        images, pilot, original, 1200, "calibration"
    ):
        train[k].append((gt[m], linear[m], gp[m], std[m]))
    model = {k: fit_pattern(v) for k, v in train.items()}
    (out / "model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    del train
    fresh = dict.fromkeys(extension(images), "extension")
    rows = []
    for split, folder, partition, seed in [
        ("test", pilot, original, 1200),
        ("extension", extra, fresh, 1500),
    ]:
        for name, k, gt, m, linear, gp, std in cases(
            images, folder, partition, seed, split
        ):
            hybrid, unc = combine(linear, gp, std, model[k])
            for method, mean, sigma in [
                ("linear", linear, None),
                ("gp", gp, std),
                ("hybrid", hybrid, unc),
            ]:
                scores = compute_metrics(gt, mean, m, sigma)
                if sigma is not None:
                    scores["coverage_gap"] = abs(scores["coverage_90"] - 0.9)
                    scores["mean_std"] = sigma[m].mean()
                rows.append(
                    dict(split=split, name=name, pattern=k, method=method, **scores)
                )
                if method == "gp":
                    scaled = std * model[k]["gp_scale"]
                    metrics = compute_metrics(gt, mean, m, scaled)
                    rows.append(
                        dict(
                            split=split,
                            name=name,
                            pattern=k,
                            method="gp_scaled",
                            coverage_gap=abs(metrics["coverage_90"] - 0.9),
                            mean_std=scaled[m].mean(),
                            **metrics,
                        )
                    )
    df = pd.DataFrame(rows)
    if not np.isfinite(df[["PSNR", "SSIM", "MSE", "Pearson"]]).all().all():
        raise ValueError("nonfinite primary score")
    df.to_csv(out / "metrics.csv", index=False)
    for group, file in [
        (["split", "method"], "average"),
        (["split", "pattern", "method"], "patterns"),
    ]:
        table = df.groupby(group).mean(numeric_only=True)
        table.insert(0, "cases", df.groupby(group).size())
        table.to_csv(out / (file + ".csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("images", "pilot", "extension", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    benchmark(a.images, a.pilot, a.extension, a.output)
