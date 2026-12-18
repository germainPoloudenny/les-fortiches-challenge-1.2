import json
import numpy as np
import pytest

import scar
from sicm import SPECS
from hybrid import pattern_for, fit_pattern, combine
from predict_sicm import main


@pytest.mark.parametrize("key", list(SPECS))
def test_geometry(key):
    for seed in range(5):
        mask = scar.make_mask((200, 300), [SPECS[key]], seed=seed)
        assert pattern_for(mask) == key


def test_reject_out_of_scope():
    m = np.zeros((200, 300), bool)
    m[:30] = True
    with pytest.raises(ValueError):
        pattern_for(m)
    m[7, 1] = False
    with pytest.raises(ValueError):
        pattern_for(m)
    with pytest.raises(ValueError):
        fit_pattern([])


def test_mixture():
    gt = np.array([1.0, 2.0, 3.0, 4.0])
    linear = gt - 1
    gp = gt + np.array([2.0, 2.0, 4.0, 4.0])
    std = np.ones(4)
    params = fit_pattern([(gt, linear, gp, std)])
    assert params["weight"] == pytest.approx(0.25)
    mean, s = combine(linear, gp, std, params)
    np.testing.assert_array_equal(mean - gt, [-0.25, -0.25, 0.25, 0.25])
    np.testing.assert_allclose(s, 0.25 / 1.645)
    with pytest.raises(ValueError):
        combine(linear, gp, std, dict(weight=2, scale=1))


def test_hybrid_cli(tmp_path):
    gt = np.random.default_rng(42).integers(0, 60000, (64, 64))
    m = scar.make_mask(gt.shape, [SPECS["regular_50"]], seed=7)
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"regular_50": {"weight": 0.4, "scale": 1.1}}))
    np.save(tmp_path / "mask.npy", m)
    runs = []
    for i, hidden in enumerate([np.nan, 1e10]):
        np.save(tmp_path / "image.npy", np.where(m, hidden, gt))
        out = tmp_path / str(i)
        main(
            [
                str(tmp_path / "image.npy"),
                str(tmp_path / "mask.npy"),
                str(out),
                "--hybrid",
                str(model),
            ]
        )
        mean, std = [np.load(out / k) for k in ("mean.npy", "std.npy")]
        np.testing.assert_array_equal(mean[~m], gt[~m])
        assert (std[m] > 0).all() and (std[~m] == 0).all()
        runs.append((mean, std))
    np.testing.assert_array_equal(*runs)
