import json
import numpy as np
import pytest

from fillgaps.reconstruct import build_prior_mean
from predict_sicm import main
from local_scale import fit, apply_local


def test_quantile():
    x = np.arange(1000) / 1000
    design = np.column_stack([np.ones_like(x), x])
    ratio = np.exp(x) * np.random.default_rng(42).uniform(0.1, 2, len(x))
    coef = fit(design, ratio)
    assert np.mean(ratio <= 1.645 * np.exp(design @ coef)) == pytest.approx(0.90)
    assert coef[1] > 0
    with pytest.raises(ValueError):
        fit(design, ratio * np.nan)


@pytest.mark.parametrize("kind", ["noise", "too_few"])
def test_negative_controls(kind):
    y = np.random.default_rng(7).standard_normal((96, 96)).astype("f")
    mask = np.ones_like(y, bool)
    if kind == "too_few":
        mask[10:] = False
    _, info = build_prior_mean(np.where(mask, y, 0), mask, "stem_cv")
    assert not info["lattice"]["lattice"]
    assert info["lattice"]["reason"]


@pytest.mark.parametrize("mode", ["local", "stem"])
def test_hidden_values(mode, tmp_path):
    i, j = np.indices((96, 96))
    y = np.cos(2 * np.pi * (i + 0.35 * j) / 12) + np.sin(2 * np.pi * (j - 0.3 * i) / 13)
    y += np.random.default_rng(32).normal(0, 0.15, y.shape)
    m = np.zeros(y.shape, bool)
    m[::2] = True
    np.save(tmp_path / "m.npy", m)
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(
            {
                "regular_50": {
                    "weight": 0.7,
                    "scale": 1.1,
                    "local": [0, 0.4, 0.2, 0.1, 0.3],
                }
            }
        )
    )
    args = ["--stem-cv"] if mode == "stem" else ["--hybrid", str(model)]
    predictions = []
    for n, poison in enumerate([np.nan, 1e15]):
        np.save(tmp_path / "y.npy", np.where(m, poison, y))
        out = tmp_path / str(n)
        main([str(tmp_path / "y.npy"), str(tmp_path / "m.npy"), str(out), *args])
        if mode == "stem":
            assert json.loads((out / "lattice.json").read_text())["lattice"]
        mean, std = [np.load(out / k) for k in ("mean.npy", "std.npy")]
        np.testing.assert_array_equal(mean[~m], y[~m])
        assert (std[m] > 0).all() and (std[~m] == 0).all()
        predictions.append((mean, std))
    np.testing.assert_array_equal(*predictions)


def test_invalid_coefficients():
    with pytest.raises(ValueError):
        apply_local(None, None, None, None, None, [np.nan] * 5)
