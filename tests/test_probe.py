import numpy as np
import pytest
from probe import inspect_gaps


@pytest.mark.parametrize("pos", [3, 5])
def test_probe(pos):
    a = np.full((200, 300), 500.0, float)
    a[-1] = 65535
    rows = np.r_[0, 8:200]
    a[pos] = 35000
    seen = []

    def sensor(ids):
        seen.extend(ids)
        return a[ids]

    out = inspect_gaps(rows, a[rows], sensor, "thirds", 200)
    assert set(seen) == set(range(1, 8)) and len(seen) == 7
    assert out.alerts == [(0, 8)]
    assert np.array_equal(out.values, a)


def test_no_gap_or_no_trigger():
    a = np.full((200, 300), 500.0)
    for rows in [np.arange(0, 200), np.r_[0, 8:200]]:
        if len(rows) < 200:
            a[0] = 0
            a[-1] = 65535
        out = inspect_gaps(
            rows, a[rows], lambda ids: pytest.fail("unexpected read"), "thirds"
        )
        assert not out.alerts and not len(out.extra)


def test_hidden_spike():
    a = np.full((200, 300), 500.0)
    a[5] = 60000
    rows = np.r_[0, 8:200]
    out = inspect_gaps(rows, a[rows], lambda ids: a[ids], "middle", 200)
    assert not out.alerts and list(out.extra) == [4]


def test_invalid_sensor():
    a = np.full((200, 300), 500.0)
    rows = np.r_[0, 8:200]
    with pytest.raises(ValueError):
        inspect_gaps(rows, a[rows], lambda ids: a[ids] * np.nan, "thirds", 200)


@pytest.mark.parametrize("policy,expected", [("thirds", 4), ("middle", 2)])
def test_shifted_pair(policy, expected):
    rows = np.r_[0, 8:200:2, 199]
    found = 0
    for start in range(1, 7):
        a = np.full((200, 300), 500.0, float)
        a[199] = 65535
        a[start : start + 2] = 45000
        out = inspect_gaps(rows, a[rows], lambda ids: a[ids], policy)
        if out.alerts:
            found += 1
            assert set(range(1, 8)) <= set(out.rows)
        assert len(out.rows) <= 176
    assert found == expected


def test_insufficient_reserved_budget():
    rows = np.r_[0, 8:200:2, 199]
    a = np.full((200, 300), 500.0, float)
    out = inspect_gaps(
        rows,
        a[rows],
        lambda ids: pytest.fail("budget exceeded"),
        "thirds",
        len(rows) + 6,
    )
    assert not len(out.extra)


def test_same_data_after_interleaving():
    rows = np.r_[0, 8:200:2, 199]
    a = np.full((200, 300), 500.0, float)
    a[3] = 45000

    def run(policy):
        return inspect_gaps(rows, a[rows], lambda ids: a[ids], policy)

    first = run("thirds")
    run("middle")
    a[9:199:2] = 65535
    second = run("thirds")
    np.testing.assert_array_equal(first.extra, second.extra)
    np.testing.assert_array_equal(first.values, second.values)


def test_extreme_short_gap():
    rows = np.r_[0, 4:190:2, 196, 199]
    a = np.full((200, 300), 500.0, float)
    a[0] = 100
    a[1] = 45000
    a[199] = 65535
    out = inspect_gaps(rows, a[rows], lambda ids: a[ids], "extreme")
    assert out.alerts == [(0, 4)]
    assert set(out.extra) >= {1, 2, 3}


def test_guard_keeps_strict_budget():
    rows = np.r_[0, 8:156:2, 199]
    assert len(rows) == 76
    a = np.full((200, 300), 500.0)
    a[3] = 45000
    a[-1] = 65535
    out = inspect_gaps(rows, a[rows], lambda ids: a[ids], "guard")
    assert len(out.rows) < 80
