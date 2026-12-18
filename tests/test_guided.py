from _paths import SRC as ROOT
import json
import numpy as np
import pytest

from guided import sequence, choose, uncertainty
from scan_rows import initial


def test_local_priority():
    a = np.zeros((200, 300))
    a[10] = 1
    plan = choose(a)
    assert 10 in plan and len(set(plan)) == 26 and (plan[[0, -1]] == [0, 199]).all()
    np.testing.assert_array_equal(choose(a * 0), initial(200))
    with pytest.raises(ValueError):
        choose(a * np.nan)


@pytest.mark.parametrize("policy", ["auto", "guided", "watch"])
def test_replay(policy):
    m = json.loads((ROOT / "time.json").read_text())
    y, x = np.indices((200, 300))
    gt = 1000 + 120 * x + 2 * y + 500 * np.sin(y * 0.35 + x * 0.03)

    def run(a, b):
        return list(sequence(gt, [lambda ids: a[ids], lambda ids: b[ids]], m, policy))

    a, b = run(gt, gt)
    np.testing.assert_array_equal(a["next_plan"], b["requests"][:26])
    mask = np.ones(200, bool)
    mask[a["rows"]] = False
    assert mask.any() and (a["std"][mask] > 0).all() and not a["std"][~mask].any()
    hidden = gt.copy()
    hidden[mask] = np.nan
    aa, bb = run(hidden, gt)
    for left, right in [(a, aa), (b, bb)]:
        for k in left:
            np.testing.assert_array_equal(left[k], right[k])
    c, d = run(gt, np.zeros_like(gt))
    for k in a:
        np.testing.assert_array_equal(a[k], c[k])
    assert len(set(d["requests"])) == len(d["requests"]) == 200 and not d["std"].any()
    np.testing.assert_array_equal(d["next_plan"], initial(200))


def test_watch_budget():
    from guided import watch_row

    s = np.zeros((200, 300))
    s[41] = 1000
    assert watch_row(41, s, 78)
    assert not watch_row(41, s, 79)
    assert not watch_row(41, s, 176)
    assert not watch_row(41, s * 0, 78)
    assert not watch_row(-1, s, 80)
