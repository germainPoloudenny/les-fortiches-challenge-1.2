import json
import numpy as np
import pandas as pd
import pytest

from scan_rows import simulate, POLICIES, BUDGETS, next_rows
from stop_rows import stop, validate, calibrate
from replay_rows import main


@pytest.mark.parametrize("policy", POLICIES)
def test_scan(policy):
    data = np.random.default_rng(42).integers(0, 60000, (200, 30), dtype=np.uint16)
    seen = set()

    def read(ids):
        assert not seen.intersection(ids)
        seen.update(ids)
        return data[ids]

    for b, (count, rows, mean, _) in zip(
        BUDGETS, simulate(data.shape, read, policy), strict=True
    ):
        assert set(rows) == seen and len(seen) == b == count
        np.testing.assert_array_equal(mean[rows], data[rows])


def test_priority():
    rows = np.array([0, 8, 12])
    values = np.array([[0.0], [1.0], [100.0]])
    assert next_rows(rows, values, 1, "regular")[0] == 4
    assert next_rows(rows, values, 1, "adaptive")[0] == 10


@pytest.mark.parametrize("policy", POLICIES)
def test_causality(tmp_path, policy):
    data = np.random.default_rng(1).integers(1, 60000, (200, 300), dtype=np.uint16)
    model = {p: {str(b): (-100 if b < 76 else 100) for b in BUDGETS} for p in POLICIES}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    for n in range(2):
        out = tmp_path / str(n)
        np.save(tmp_path / "data.npy", data)
        main(
            [
                str(tmp_path / "data.npy"),
                str(out),
                "--model",
                str(path),
                "--target",
                "40",
                "--policy",
                policy,
            ]
        )
        rows = np.load(out / "rows.npy")
        assert len(rows) == 76
        data[np.setdiff1d(np.arange(200), rows)] = 0
    for name in ["rows.npy", "mean.npy", "decision.json"]:
        assert (tmp_path / "0" / name).read_bytes() == (
            tmp_path / "1" / name
        ).read_bytes()


def test_exhaustion_and_false_stop():
    group = pd.DataFrame(dict(lines=BUDGETS, predicted=30.0, PSNR=32.0, SSIM=0.9))
    r = stop(group, 40)
    assert r["reason"] == "budget_exhausted" and r["lines"] == 176
    assert r["first_possible"] is None and not r["confirmed"]
    group.loc[1, "predicted"] = 42
    r = stop(group, 40)
    assert r["false_stop"] and r["lines"] == 51
    with pytest.raises(ValueError):
        calibrate(group.assign(split="test"))
    with pytest.raises(ValueError):
        validate(group.assign(split="test", name="x"))
