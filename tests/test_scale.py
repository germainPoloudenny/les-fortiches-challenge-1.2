import json

import numpy as np
import pytest
import tifffile

from fillgaps import cli


@pytest.mark.parametrize("extreme", [-5, 23])
def test_evaluate_observed_scale(tmp_path, capsys, extreme):
    image = np.linspace(2, 6, 32 * 32).reshape(32, 32).astype("f")
    mask = np.ones_like(image, bool)
    mask[1::2] = False
    image[~mask] = extreme
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "mask.npy", mask)
    source = str(tmp_path / "image.npy")
    mask_path = str(tmp_path / "mask.npy")
    prediction = tmp_path / "mean.tif"
    cli.main(["reconstruct", source, "--mask", mask_path, "--method", "linear",
              "--out", str(tmp_path)])
    capsys.readouterr()
    cli.main(["evaluate", source, str(prediction), "--mask", mask_path])
    scores = json.loads(capsys.readouterr().out)
    expected = (image - image[mask].min()) / np.ptp(image[mask])
    actual = tifffile.imread(prediction)
    np.testing.assert_allclose(actual[mask], expected[mask])
    assert scores["mse_missing"] == pytest.approx(np.mean((expected[~mask] - actual[~mask])**2))


@pytest.mark.parametrize("mask", [np.zeros(2, bool), np.ones(2, bool), np.ones(3, bool)])
def test_invalid_measurements(mask):
    with pytest.raises(ValueError):
        cli.measured_input(np.array([1., np.nan]), mask)
