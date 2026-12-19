"""T08 獨立回歸，保留極小正寬高及原圖的半開邊界。"""

import numpy as np
import pytest

from chestxraylab.localization import pointing_game


@pytest.mark.parametrize(
    ("box", "hits"),
    [
        pytest.param((512, 512, 1e-14, 1), 1, id="thin-width"),
        pytest.param((512, 512, 1, 1e-14), 1, id="thin-height"),
        pytest.param((512, 512, 1e-14, 1e-14), 1, id="thin-both"),
        pytest.param((511, 512, 1, 1e-14), 0, id="exclude-right"),
        pytest.param((512, 511, 1e-14, 1), 0, id="exclude-bottom"),
    ],
)
def test_pointing_game_half_open_edges(box, hits):
    """單格中心恰在左上角必須命中，恰在右界或下界必須未命中。"""
    key = ("single", "Mass")
    result = pointing_game({key: np.ones((1, 1))}, {key: [box]})
    assert result == {"Mass": {"hits": hits, "count": 1, "rate": float(hits)}}
