"""Adapter for the 1.2 starter kit. True denotes a missing pixel throughout."""

from pathlib import Path
import hashlib
import io
import zipfile

import numpy as np
from PIL import Image
from fillgaps.cli import measurement_scale, measured_input
from fillgaps.reconstruct import reconstruct

DIGEST = "1b1ff55719739388806e37cb6f662b7e8c458384fc2684a75534fddde82251c1"
SPECS = {
    **{f"random_{p}": ("random_rows", dict(fraction=p / 100)) for p in (25, 50, 75)},
    "regular_25": ("regular_rows", dict(interval=4)),
    "regular_50": ("regular_rows", dict(interval=2)),
    "regular_75": ("regular_rows", dict(interval=4, keep_every=True)),
    "runs": (
        "pixel_runs",
        dict(fraction_lines=1.0, length_range=(8, 16), gap_range=(8, 16)),
    ),
}


def predict(
    data: np.ndarray,
    missing: np.ndarray,
    method: str = "gp",
    prior: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if method not in ("linear", "gp") or missing.dtype != bool or data.ndim != 2:
        raise ValueError("expected linear or gp, 2D image and boolean missing mask")
    if not missing.any():
        raise ValueError("nothing to predict")
    observed = ~missing
    low, span = measurement_scale(data, observed)
    if prior is not None:
        if prior.shape != data.shape or not np.isfinite(prior).all():
            raise ValueError("invalid prior")
        prior = ((prior - low) / span).astype("f")
    out = reconstruct(
        measured_input(data, observed),
        observed,
        modality="sicm",
        method=method,
        n_samples=8,
        seed=42,
        prior=prior,
    )
    mean = low + span * out["mean"].astype(float)
    mean[observed] = data[observed]
    std = None if out["std"] is None else span * out["std"].astype(float)
    if not np.isfinite(mean).all() or (
        std is not None
        and (
            not np.isfinite(std).all()
            or (std[missing] <= 0).any()
            or std[observed].any()
        )
    ):
        raise ValueError("invalid prediction or uncertainty")
    return mean, std


def read_image(archive: Path, name: str) -> np.ndarray:
    with zipfile.ZipFile(archive) as z, Image.open(io.BytesIO(z.read(name))) as im:
        a = np.asarray(im)
    if a.shape != (200, 300) or a.dtype != np.uint16:
        raise ValueError(name)
    return a


def inventory(archive: Path):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected Images.zip")
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if not n.endswith("/"))
    png = [n for n in names if n.endswith(".png")]
    days = sorted({n[7:17] for n in png})
    selected = {}
    for i, day in enumerate(days):
        group = [n for n in png if n[7:17] == day]
        for j in np.linspace(0, len(group) - 1, 4, dtype=int):
            selected[group[j]] = "calibration" if i < 4 else "test"
    if (
        len(selected) != 28
        or len(set(hashlib.sha256(read_image(archive, n)).digest() for n in selected))
        != 28
    ):
        raise ValueError("unexpected sample or duplicate image")
    return names, selected
