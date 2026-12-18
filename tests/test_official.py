import numpy as np
import pytest

import scar
from evaluate import compute_metrics
from predict_sicm import main
from sicm import predict, SPECS
from score_sicm import fit_scale
from sequence_sicm import simulate


def test_prediction_without_leakage(tmp_path):
    gt = np.random.default_rng(42).integers(100, 65000, (64, 64), dtype=np.uint16)
    m = scar.make_mask(gt.shape, [SPECS["random_50"]], seed=6)
    outputs = []
    for i, hidden in enumerate([np.nan, 1e9]):
        path = tmp_path / str(i)
        np.save(tmp_path / "mask.npy", m * (255 if i else 1))
        np.save(tmp_path / "image.npy", np.where(m, hidden, gt))
        main(
            [tmp_path.as_posix() + "/image.npy", str(tmp_path / "mask.npy"), str(path)]
        )
        mean, std = [np.load(path / k) for k in ("mean.npy", "std.npy")]
        np.testing.assert_array_equal(mean[~m], gt[~m])
        assert (std[~m] == 0).all() and (std[m] > 0).all()
        outputs.append((mean, std))
    np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("bad", [False, True])
def test_invalid_mask(bad):
    with pytest.raises(ValueError):
        predict(np.zeros((64, 64)), np.full((64, 64), bad))


@pytest.mark.parametrize("delta", [1, 200, -27])
def test_official_units(delta):
    gt = np.arange(256).reshape(16, 16).astype(float)
    m = scar.make_mask(gt.shape, [SPECS["regular_50"]], seed=4)
    metrics = compute_metrics(gt, gt + m * delta, m, np.full_like(gt, 10.0))
    assert metrics["MSE"] == delta**2
    assert metrics["PSNR"] == pytest.approx(20 * np.log10(255 / abs(delta)))
    assert metrics["coverage_90"] == float(abs(delta) <= 16.45)
    with pytest.raises(ValueError):
        compute_metrics(gt, np.where(m, np.nan, gt), m)


def test_scale():
    residual = np.arange(1, 101)
    scale = fit_scale([residual[:20], residual[20:]])
    assert (residual <= 1.645 * scale).mean() == 0.90
    with pytest.raises(ValueError):
        fit_scale([np.array([np.nan])])


@pytest.mark.parametrize("strategy", ["regular", "predictive"])
def test_temporal(strategy):
    frames = np.random.default_rng(11).uniform(50, 60000, (3, 64, 64))
    first = list(simulate(frames, strategy))
    frames[2] *= 2
    second = list(simulate(frames, strategy))
    for k in (1, 2, 3):
        np.testing.assert_array_equal(first[0][k], second[0][k])
    np.testing.assert_array_equal(first[1][1], second[1][1])
    assert first[1][1].sum() == 32
