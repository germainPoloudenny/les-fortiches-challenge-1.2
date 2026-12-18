import _paths  # Enable direct execution as well as pytest.
import sys
import numpy as np
import pytest
import tifffile

from fillgaps import cli


@pytest.mark.parametrize("command", ["reconstruct", "plan-next"])
def test_hidden(tmp_path, command, monkeypatch, capsys):
    rng = np.random.default_rng(42)
    data = rng.uniform(2, 5, (2, 64, 64)).astype("f")
    mask = np.ones_like(data, bool)
    mask[:, 1::2] = False
    if command == "reconstruct":
        data, mask = data[0], mask[0]
    np.save(tmp_path / "mask.npy", mask)
    calls = []
    original = cli.reconstruct

    def observe(y, m, **kwargs):
        result = original(y, m, **kwargs)
        calls.extend([y[m].copy(), result["mean"], result["std"]])
        return result

    monkeypatch.setattr(cli, "reconstruct", observe)
    runs = []
    for i, hidden in enumerate([99, -55]):
        calls.clear()
        np.save(tmp_path / "image.npy", np.where(mask, data, hidden))
        single = command == "reconstruct"
        output = tmp_path / (str(i) if single else f"{i}.npy")
        cli.main([command, str(tmp_path / "image.npy"), "--mask" if single else "--masks",
                  str(tmp_path / "mask.npy"), "--out", str(output), "--modality", "spm",
                  "--samples", "4", *([] if single else ["--budget", "0.5"])])
        calls.append(tifffile.imread(output / "mean.tif") if single else np.load(output))
        runs.append(calls.copy())
    assert len(runs[0]) == (4 if single else 7)
    for a, b in zip(*runs, strict=True):
        assert np.array_equal(a, b), "hidden values affected the pipeline"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", f"{__file__}::test_hidden[{sys.argv[1]}]"]))
