from _paths import SRC as ROOT
import pytest
import pandas as pd
import numpy as np

from scan_rows import BUDGETS, POLICIES
from early_stop import fit, decisions
from audit_early import pair
from replay_rows import main


def test_fit_and_holdout():
    data = pd.DataFrame(
        [
            dict(
                name=str(i),
                policy=p,
                lines=b,
                split="calibration",
                proxy=35,
                PSNR=35 + i,
            )
            for i in range(16)
            for p in POLICIES
            for b in BUDGETS
        ]
    )
    models = fit(data)
    ref, new = models["reference"], models["reserved"]
    assert ref["regular"] == new["regular"]
    assert ref["adaptive"]["26"] == new["adaptive"]["26"]
    assert new["adaptive"]["51"] == 2.0
    with pytest.raises(ValueError):
        fit(data.assign(split="test"))
    with pytest.raises(ValueError):
        fit(data.drop(7))


def test_unpaired_and_no_stop():
    data = pd.DataFrame(
        dict(name="example", policy="adaptive", lines=BUDGETS, PSNR=40.0, proxy=30.0)
    )
    model = {"adaptive": {str(k): 0 for k in BUDGETS}}
    rows = decisions(data, dict(reference=model, reserved=model))
    assert rows.exhausted.all() and (rows.lines == 176).all()
    assert rows[rows.target == 40].achieved.all()
    assert (pair(rows).difference == 0).all()
    with pytest.raises(ValueError):
        pair(rows.iloc[1:])
    with pytest.raises(ValueError):
        decisions(data.iloc[1:], dict(reference=model))


def test_blind_early(tmp_path):
    i, j = np.indices((200, 300))
    frame = (j * 100 + i * 2).astype(np.uint16)
    model = ROOT / "early.json"
    for k in (0, 1):
        np.save(tmp_path / "data.npy", frame)
        out = tmp_path / str(k)
        main(
            [
                str(tmp_path / "data.npy"),
                str(out),
                "--model",
                str(model),
                "--policy",
                "adaptive",
                "--target",
                "40",
            ]
        )
        rows = np.load(out / "rows.npy")
        assert len(rows) == 26
        frame[np.setdiff1d(np.arange(200), rows)] = 65535
    for name in ["rows.npy", "mean.npy", "decision.json"]:
        assert (tmp_path / "0" / name).read_bytes() == (
            tmp_path / "1" / name
        ).read_bytes()
