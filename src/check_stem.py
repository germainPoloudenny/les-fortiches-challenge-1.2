import argparse
from pathlib import Path
import hashlib

DIGEST = "b3f7f6ec956a053eb3f8936436fa470aefe24e21505abdd1a0d1a9b4f8eb43ee"


def predict_stem(data, m, mod="stem_cv", method="gp"):
    import numpy as np
    from fillgaps.cli import measured_input, measurement_scale
    from fillgaps.reconstruct import reconstruct

    if data.ndim != 2 or data.shape != m.shape or m.dtype != bool or not m.any():
        raise ValueError("expected 2D STEM image and nonempty missing mask")
    low, span = measurement_scale(data, ~m)
    y = measured_input(data, ~m)
    o = reconstruct(y, ~m, modality=mod, method=method, n_samples=8, seed=42)
    mean = low + span * o["mean"].astype(float)
    mean[~m] = data[~m]
    std = None if o["std"] is None else span * o["std"].astype(float)
    info = o["info"].get("lattice", {})
    if not np.isfinite(mean).all() or (
        std is not None
        and (not np.isfinite(std).all() or (std[m] <= 0).any() or std[~m].any())
    ):
        raise ValueError("invalid STEM prediction")
    return mean, std, info


def check(job):
    import numpy as np
    from PIL import Image
    from sicm import SPECS
    from fillgaps.metrics import lattice_fidelity
    from evaluate import compute_metrics
    import scar

    path, k = job
    with Image.open(path) as im:
        gt = np.asarray(im.convert("F"), dtype=float)[128:384, 128:384]
    m = scar.make_mask(gt.shape, [SPECS[k]], seed=1712)
    data = np.where(m, np.nan, gt)
    rows = []
    for label, mod, method in [
        ("linear", "stem", "linear"),
        ("gp", "spm", "gp"),
        ("gp_lattice", "stem", "gp"),
        ("validated", "stem_cv", "gp"),
    ]:
        mean, std, info = predict_stem(data, m, mod, method)
        rows.append(
            dict(
                pattern=k,
                r2=info.get("r2"),
                held_gain=info.get("held_gain"),
                reason=info.get("reason"),
                method=label,
                lattice_used=bool(info.get("lattice")),
                bragg_error=lattice_fidelity(gt, mean),
                **compute_metrics(gt, mean, m, std),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if hashlib.sha256(a.image.read_bytes()).hexdigest() != DIGEST:
        p.error("unexpected aluminium micrograph")
    from concurrent.futures import ProcessPoolExecutor
    from sicm import SPECS
    import pandas as pd

    with ProcessPoolExecutor(3) as pool:
        rows = [
            r for group in pool.map(check, [(a.image, k) for k in SPECS]) for r in group
        ]
    pd.DataFrame(rows).to_csv(a.output, mode="x", index=False)
