import pytest

from diffusion.constants import DEFAULT_DIFFUSIVITY, STABILITY_LIMIT_2D, max_stable_dt


def test_defaults() -> None:
    assert DEFAULT_DIFFUSIVITY == 1.0
    assert STABILITY_LIMIT_2D == 0.25


def test_max_stable_dt() -> None:
    assert max_stable_dt(1.0, 1.0) == 0.25
    assert max_stable_dt(2.0, 1.0) == 0.125
    assert max_stable_dt(1.0, 0.5) == 0.0625


def test_max_stable_dt_validates() -> None:
    with pytest.raises(ValueError):
        max_stable_dt(0.0, 1.0)
    with pytest.raises(ValueError):
        max_stable_dt(1.0, 0.0)
