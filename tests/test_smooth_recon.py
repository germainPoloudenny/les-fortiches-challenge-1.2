import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import _paths  # noqa: F401
from smooth_recon import reconstruct_rows, predict


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:200, 0:300]
    z = 30000 + 12000 * np.sin(x / 23.0) * np.cos(y / 31.0) + 800 * rng.standard_normal((200, 300))
    return np.clip(z, 0, 65535).astype(np.uint16)


def test_measured_rows_exact_and_matches_scipy():
    gt = _frame()
    rows = np.unique(np.r_[0, np.random.default_rng(1).choice(np.arange(1, 199), 60, replace=False), 199])
    rec = reconstruct_rows(rows, gt[rows])
    np.testing.assert_array_equal(rec[rows], gt[rows])
    ref = np.clip(PchipInterpolator(rows, gaussian_filter1d(gt[rows].astype(float), 1.0, axis=1), axis=0)(np.arange(200)), 0, 65535)
    ref[rows] = gt[rows]
    np.testing.assert_allclose(rec, ref, rtol=0, atol=1e-6)


def test_beats_linear_on_noisy_frame():
    gt = _frame(2).astype(float)
    rows = np.linspace(0, 199, 60).round().astype(int)
    lin = np.vstack([np.interp(np.arange(200), rows, gt[rows, c]) for c in range(300)]).T
    rec = reconstruct_rows(rows, gt[rows])
    hidden = np.setdiff1d(np.arange(200), rows)
    assert np.mean((rec[hidden] - gt[hidden]) ** 2) < np.mean((lin[hidden] - gt[hidden]) ** 2)


def test_predict_requires_whole_lines_and_edges():
    gt = _frame().astype(float)
    m = np.ones(gt.shape, bool)
    m[[0, 50, 199]] = False
    mean, std = predict(np.where(m, np.nan, gt), m)
    assert std is None and np.isfinite(mean).all()
    m[50, 10] = True
    with pytest.raises(ValueError):
        predict(np.where(m, np.nan, gt), m)
    with pytest.raises(ValueError):
        reconstruct_rows(np.array([5, 100]), gt[[5, 100]])
