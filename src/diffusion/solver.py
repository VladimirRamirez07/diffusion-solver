"""Run the explicit solver for many steps, applying boundary conditions.

At each step the field is advanced one FTCS step and then the chosen boundary
condition is re-imposed on the border cells. With Dirichlet boundaries the field
relaxes toward a steady state; with Neumann (insulated) boundaries the total
heat in the interior is conserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import Enum

import numpy as np

from diffusion.boundaries import apply_dirichlet, apply_neumann
from diffusion.field import Field
from diffusion.stepper import step


class Boundary(str, Enum):
    """Supported boundary conditions."""

    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"


@dataclass
class SolveResult:
    """The outcome of a run: the final field plus optional snapshots over time."""

    field: Field
    steps: int
    times: list[float] = dataclass_field(default_factory=list)
    snapshots: list[np.ndarray] = dataclass_field(default_factory=list)


def _apply_boundary(values: np.ndarray, boundary: Boundary, value: float) -> None:
    if boundary is Boundary.DIRICHLET:
        apply_dirichlet(values, value)
    else:
        apply_neumann(values)


def solve(
    field: Field,
    diffusivity: float,
    dt: float,
    steps: int,
    boundary: Boundary = Boundary.DIRICHLET,
    boundary_value: float = 0.0,
    snapshot_every: int = 0,
) -> SolveResult:
    """Advance the field ``steps`` times, re-imposing the boundary each step.

    If ``snapshot_every`` is greater than zero, a copy of the field is recorded
    at the start and every ``snapshot_every`` steps. Raises ValueError for a
    non-positive step count.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")

    current = field.copy()
    _apply_boundary(current.values, boundary, boundary_value)

    times: list[float] = []
    snapshots: list[np.ndarray] = []

    def record(step_index: int) -> None:
        if snapshot_every > 0 and step_index % snapshot_every == 0:
            times.append(step_index * dt)
            snapshots.append(current.values.copy())

    record(0)
    for i in range(1, steps + 1):
        current = step(current, diffusivity, dt)
        _apply_boundary(current.values, boundary, boundary_value)
        record(i)

    return SolveResult(field=current, steps=steps, times=times, snapshots=snapshots)
