import numpy as np
import pytest

from fillgaps.masks import make_mask, KINDS, is_line_mask
from fillgaps.reconstruct import reconstruct
from fillgaps.synthetic import make_image, make_series
from fillgaps.metrics import evaluate
from fillgaps.temporal import plan_skips, SequenceModel


@pytest.mark.parametrize("kind", KINDS)
def test_mask_fraction(kind):
    m = make_mask((128, 128), kind, 0.5, seed=0)
    assert m.dtype == bool
    assert abs((~m).mean() - 0.5) < 0.08


def test_line_mask_detection():
    assert is_line_mask(make_mask((64, 64), "random_lines", 0.5, seed=1))
    assert not is_line_mask(make_mask((64, 64), "random_pixels", 0.5, seed=1))


def test_measured_pixels_bitwise_preserved_and_no_leak():
    gt = make_image("spm", (96, 96), seed=1)
    m = make_mask(gt.shape, "random_lines", 0.5, seed=2)
    poisoned = gt.copy()
    poisoned[~m] = 123.0                      # values at missing pixels must be ignored
    o = reconstruct(poisoned, m, modality="spm", n_samples=4)
    assert np.array_equal(o["mean"][m], gt[m])
    assert np.all(o["std"][m] == 0)
    assert np.all(o["samples"][:, m] == gt[m])
    o2 = reconstruct(gt, m, modality="spm", n_samples=4)
    assert np.allclose(o["mean"], o2["mean"], atol=1e-5)
    assert o["mean"][~m].max() < 5


def test_gp_beats_linear_on_stem_lattice():
    gt = make_image("stem", (128, 128), seed=3)
    m = make_mask(gt.shape, "random_lines", 0.5, seed=4)
    o = reconstruct(gt, m, modality="auto", n_samples=8)
    lin = reconstruct(gt, m, method="linear")["mean"]
    r, rl = evaluate(gt, o["mean"], m, o["std"], modality="stem"), evaluate(gt, lin, m, modality="stem")
    assert o["info"]["modality"] == "stem"
    assert r["psnr_missing"] > rl["psnr_missing"] + 3
    assert r["lattice_err"] < rl["lattice_err"]
    assert 0.75 < r["coverage_90"] < 0.99


def test_plan_skips_respects_budget_and_runs():
    rng = np.random.default_rng(0)
    risk = rng.random(100)
    scan = plan_skips(risk, budget=0.5, max_run=2)
    assert scan[0] and scan[-1]
    assert abs((~scan).mean() - 0.5) < 0.05
    run = best = 0
    for s in scan:
        run = 0 if s else run + 1
        best = max(best, run)
    assert best <= 2


def test_sequence_model_predicts_drift():
    fr = make_series("spm", 3, (96, 96), seed=5)
    sm = SequenceModel(fr.shape[1:])
    for f in fr[:2]:
        sm.update(f, np.zeros_like(f), np.ones_like(f, bool))
    p = sm.predict_frame()
    assert np.mean((p - fr[2]) ** 2) < np.mean((fr[1] - fr[2]) ** 2) * 1.05
    assert sm.plan(budget=0.5).mean() < 0.6
