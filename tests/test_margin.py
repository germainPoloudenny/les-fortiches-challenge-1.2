from _paths import SRC as ROOT
import json
import numpy as np
import pytest

from margin_policy import select, finish, acquisitions


@pytest.mark.parametrize("budget,n", [(66, 3), (76, 3), (106, 5), (176, 0)])
def test_reserve(budget, n):
    rows = np.linspace(0, 199, budget).round().astype(int)
    a = np.linspace(0, 65535, 60000).reshape(200, 300)
    called = []

    def sensor(ids):
        called.extend(ids)
        return a[ids]

    out = finish(rows, a[rows], sensor, 40.49, True)
    assert len(called) == len(set(called)) == n
    assert len(out.rows) == budget + n
    assert not len(finish(rows, a[rows], sensor, 40.5, True).extra)


def test_choice():
    assert select({46: 2.1, 56: 1.0, 66: 2.3}) == "start_grid_ramp"
    assert select({46: 2.1, 56: 1.0, 66: 1.9}) == "start_grid"


@pytest.mark.parametrize("policy", ["auto", "fixed_margin", "auto_margin"])
def test_sensor(policy):
    m = json.loads((ROOT / "time.json").read_text())
    y, x = np.indices((200, 300))
    frame = (x * 180 + y * 20 + 600 * np.sin(y * 0.2)).astype(float) + 500

    def run(images):
        return list(
            acquisitions(frame, (lambda ids, f=f: f[ids] for f in images), m, policy)
        )

    a = run([frame, frame])
    unseen = frame.copy()
    unseen[np.setdiff1d(np.arange(200), a[0]["rows"])] = np.nan
    assert np.isnan(unseen).any()
    b = run([unseen, frame])
    c = run([frame, np.zeros_like(frame)])
    for old, new in zip(a, b, strict=True):
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])
    for k in a[0]:
        np.testing.assert_array_equal(a[0][k], c[0][k])
    assert c[1]["status"] == "repeated_rows"
    np.testing.assert_array_equal(np.sort(c[1]["requests"]), np.arange(200))
