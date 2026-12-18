import _paths  # Enable direct execution as well as pytest.
import sys
import numpy as np
import pytest

from fillgaps import cli
from fillgaps.synthetic import make_series


@pytest.mark.parametrize("strategy", ["regular", "predictive"])
def test_causal(tmp_path, capsys, strategy):
    frames = make_series("spm", 3, (64, 64), seed=6)
    path = tmp_path / "frames.npy"
    logs = []
    for value in (1, 4):
        frames[2, 0, 0] = value
        np.save(path, frames)
        cli.main(["simulate", str(path), "--strategy", strategy, "--modality", "spm",
                  "--samples", "4"])
        logs.append(capsys.readouterr().out.splitlines())
    assert len(logs[0]) == len(logs[1]) == 3
    assert logs[0][1] == logs[1][1], "future changed earlier scores"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", f"{__file__}::test_causal[{sys.argv[1]}]"]))
