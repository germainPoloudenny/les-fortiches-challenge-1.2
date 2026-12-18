import argparse
from pathlib import Path


def fit_scale(ratios):
    import numpy as np

    sample = np.concatenate(ratios)
    if not np.isfinite(sample).all() or sample.min() < 0:
        raise ValueError("invalid standardized residual")
    scale = float(np.quantile(sample, 0.90) / 1.645)
    if scale <= 0:
        raise ValueError("degenerate calibration")
    return scale


def score(images, folder, out):
    import hashlib
    import numpy as np
    import pandas as pd
    import scar
    from evaluate import compute_metrics
    from sicm import inventory, SPECS, read_image

    names, selected = inventory(images)
    cases = pd.read_csv(folder / "cases.csv")
    expected = {(n, k) for n in selected for k in SPECS}
    if set(zip(cases.name, cases.pattern)) != expected or len(cases) != len(expected):
        raise ValueError("incomplete or duplicated cases")
    out.mkdir(parents=True, exist_ok=False)
    ratios = {k: [] for k in SPECS}
    scales: dict[str, float] = {}
    rows = []
    for split in ["calibration", "test"]:
        for row in cases[cases.split == split].itertuples():
            gt = read_image(images, row.name)
            with np.load(folder / row.file) as saved:
                m, gp, std, linear = (
                    saved[k] for k in ["missing", "gp", "std", "linear"]
                )
            expected_mask = scar.make_mask(
                gt.shape, [SPECS[row.pattern]], seed=row.seed
            )
            if (
                selected[row.name] != split
                or not np.array_equal(m, expected_mask)
                or hashlib.sha256(m).hexdigest() != row.mask_sha256
                or m.sum() != row.missing
                or m.dtype != bool
                or not np.isfinite(std).all()
                or std[~m].any()
                or (std[m] <= 0).any()
            ):
                raise ValueError(row)
            methods = [("linear", linear, None), ("gp", gp, std)]
            if split == "calibration":
                ratios[row.pattern].append(np.abs(gt[m] - gp[m]) / std[m])
            else:
                methods.append(("gp_scaled", gp, std * scales[row.pattern]))
            for method, mean, uncertainty in methods:
                if not np.isfinite(mean).all() or not np.array_equal(mean[~m], gt[~m]):
                    raise ValueError("invalid reconstruction")
                metrics = compute_metrics(gt, mean, m, uncertainty)
                if uncertainty is not None:
                    metrics["coverage_gap"] = abs(metrics["coverage_90"] - 0.90)
                    metrics["mean_std"] = uncertainty[m].mean()
                rows.append(
                    dict(
                        split=split,
                        name=row.name,
                        pattern=row.pattern,
                        method=method,
                        **metrics,
                    )
                )
        if split == "calibration":
            scales = {k: fit_scale(v) for k, v in ratios.items()}
            pd.Series(scales, name="factor").rename_axis("pattern").to_csv(
                out / "scales.csv"
            )
    if len(rows) != sum(
        2 if s == "calibration" else 3 for s in selected.values()
    ) * len(SPECS):
        raise ValueError("invalid partition")
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    test = df[df.split == "test"]
    for keys, file in [(["pattern", "method"], "patterns"), (["method"], "average")]:
        table = test.groupby(keys).mean(numeric_only=True)
        table.insert(0, "cases", test.groupby(keys).size())
        table.to_csv(out / (file + ".csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("images", "folder", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    score(args.images, args.folder, args.output)
