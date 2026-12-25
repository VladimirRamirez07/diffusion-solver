import numpy as np
import pytest

from diffusion.field import Field
from diffusion.stepper import is_stable, laplacian, step


def test_laplacian_of_flat_field_is_zero() -> None:
    values = np.full((6, 6), 3.0)
    assert np.allclose(laplacian(values, dx=1.0), 0.0)


def test_laplacian_of_quadratic_is_constant() -> None:
    # u(x) = x^2  ->  d2u/dx2 = 2 everywhere.
    n = 7
    x = np.arange(n, dtype=float)
    values = np.tile(x**2, (n, 1))
    lap = laplacian(values, dx=1.0)
    assert np.allclose(lap[1:-1, 1:-1], 2.0)


def test_step_spreads_a_hot_spot() -> None:
    f = Field.point_source(9, 9, amplitude=1.0)
    before = f.values[4, 4]
    after = step(f, diffusivity=1.0, dt=0.2)
    assert after.values[4, 4] < before
    assert after.values[4, 3] > 0.0
    assert after.values[3, 4] > 0.0


def test_step_leaves_a_flat_field_unchanged() -> None:
    f = Field.uniform(6, 6, value=5.0)
    after = step(f, diffusivity=1.0, dt=0.2)
    assert np.allclose(after.values, 5.0)


def test_step_is_pure() -> None:
    f = Field.point_source(7, 7, amplitude=1.0)
    original = f.values.copy()
    step(f, diffusivity=1.0, dt=0.2)
    assert np.array_equal(f.values, original)


def test_stability_guard() -> None:
    assert is_stable(1.0, 0.25, 1.0)
    assert not is_stable(1.0, 0.26, 1.0)
    f = Field.uniform(5, 5, value=1.0)
    with pytest.raises(ValueError):
        step(f, diffusivity=1.0, dt=0.3)
    with pytest.raises(ValueError):
        step(f, diffusivity=1.0, dt=0.0)
