import numpy as np
import pytest

from diffusion.field import Field


def test_uniform() -> None:
    f = Field.uniform(5, 4, value=2.5)
    assert f.shape == (4, 5)
    assert np.all(f.values == 2.5)
    assert f.total() == pytest.approx(2.5 * 20)


def test_hot_center_is_hotter_in_the_middle() -> None:
    f = Field.hot_center(10, 10, hot=1.0, cold=0.0, fraction=0.2)
    assert f.values[5, 5] == 1.0
    assert f.values[0, 0] == 0.0
    assert 0 < f.total() < 100


def test_point_source_has_one_hot_cell() -> None:
    f = Field.point_source(7, 7, amplitude=3.0)
    assert f.values[3, 3] == 3.0
    assert f.total() == pytest.approx(3.0)


def test_copy_is_independent() -> None:
    f = Field.uniform(4, 4, value=1.0)
    g = f.copy()
    g.values[0, 0] = 99.0
    assert f.values[0, 0] == 1.0


def test_validation() -> None:
    with pytest.raises(ValueError):
        Field(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        Field(np.zeros(5))
    with pytest.raises(ValueError):
        Field(np.zeros((4, 4)), dx=0.0)
    with pytest.raises(ValueError):
        Field.hot_center(10, 10, fraction=0.0)
