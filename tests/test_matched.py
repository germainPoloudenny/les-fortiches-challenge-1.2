import numpy as np
import pytest

from matched import compare


def test_same_pixels():
    x, y = np.indices((200, 300))
    gt = np.sin(x) * 100 + y
    rows = np.r_[0:200:4, 199]
    std = np.ones_like(gt)
    std[rows] = 0
    std[3] = 3
    a = compare(gt, rows, std, 5)
    assert a["current"] == 3 and a["common_pixels"] == (200 - len(rows) - 2) * 300
    b = compare(gt, rows, std, 3)
    assert (
        b["psnr_watch"] == b["psnr_current"]
        and b["common_pixels"] == a["common_pixels"] + 300
    )
    with pytest.raises(ValueError):
        compare(gt, rows, std, 4)
