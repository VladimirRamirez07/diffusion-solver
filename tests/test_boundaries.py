import numpy as np

from diffusion.boundaries import apply_dirichlet, apply_neumann


def test_dirichlet_sets_border_and_keeps_interior() -> None:
    values = np.ones((5, 5)) * 7.0
    apply_dirichlet(values, value=0.0)
    assert np.all(values[0, :] == 0.0)
    assert np.all(values[-1, :] == 0.0)
    assert np.all(values[:, 0] == 0.0)
    assert np.all(values[:, -1] == 0.0)
    assert np.all(values[1:-1, 1:-1] == 7.0)


def test_neumann_makes_zero_gradient_at_border() -> None:
    values = np.arange(25, dtype=float).reshape(5, 5)
    apply_neumann(values)
    assert np.array_equal(values[0, :], values[1, :])
    assert np.array_equal(values[-1, :], values[-2, :])
    assert np.array_equal(values[:, 0], values[:, 1])
    assert np.array_equal(values[:, -1], values[:, -2])
