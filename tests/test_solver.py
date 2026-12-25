import numpy as np
import pytest

from diffusion.field import Field
from diffusion.solver import Boundary, solve


def test_neumann_conserves_interior_heat() -> None:
    f = Field.hot_center(21, 21, hot=1.0, cold=0.0, fraction=0.3)
    start = f.values[1:-1, 1:-1].sum()
    result = solve(f, diffusivity=1.0, dt=0.2, steps=200, boundary=Boundary.NEUMANN)
    end = result.field.values[1:-1, 1:-1].sum()
    assert end == pytest.approx(start, rel=1e-9)


def test_dirichlet_relaxes_to_boundary_value() -> None:
    f = Field.uniform(15, 15, value=0.0)
    result = solve(
        f,
        diffusivity=1.0,
        dt=0.2,
        steps=4000,
        boundary=Boundary.DIRICHLET,
        boundary_value=1.0,
    )
    interior = result.field.values[1:-1, 1:-1]
    assert interior.min() == pytest.approx(1.0, abs=1e-3)
    assert interior.max() == pytest.approx(1.0, abs=1e-3)


def test_dirichlet_zero_border_decays_hot_spot() -> None:
    f = Field.hot_center(21, 21, hot=1.0, fraction=0.3)
    before = f.values.max()
    result = solve(
        f,
        diffusivity=1.0,
        dt=0.2,
        steps=500,
        boundary=Boundary.DIRICHLET,
        boundary_value=0.0,
    )
    assert result.field.values.max() < before * 0.05


def test_solver_does_not_mutate_input() -> None:
    f = Field.point_source(9, 9, amplitude=1.0)
    original = f.values.copy()
    solve(f, diffusivity=1.0, dt=0.2, steps=10, boundary=Boundary.NEUMANN)
    assert np.array_equal(f.values, original)


def test_snapshots_are_recorded() -> None:
    result = solve(
        Field.uniform(5, 5, value=1.0),
        diffusivity=1.0,
        dt=0.1,
        steps=10,
        snapshot_every=5,
    )
    assert len(result.snapshots) == 3
    assert result.times == [0.0, 0.5, 1.0]


def test_solver_validates_steps() -> None:
    with pytest.raises(ValueError):
        solve(Field.uniform(5, 5), diffusivity=1.0, dt=0.1, steps=0)
