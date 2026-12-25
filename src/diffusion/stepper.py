"""One explicit (FTCS) finite-difference time step of the diffusion equation.

The Laplacian is approximated on interior cells with the standard 5-point
stencil, and the field is advanced with u_new = u + D * dt * laplacian(u). The
step is only stable while D * dt / dx^2 stays at or below 1/4 (see
``diffusion.constants``), so the stepper refuses larger time steps.
"""

from __future__ import annotations

import numpy as np

from diffusion.constants import STABILITY_LIMIT_2D
from diffusion.field import Field


def laplacian(values: np.ndarray, dx: float) -> np.ndarray:
    """5-point Laplacian on interior cells; border cells are left at zero."""
    lap = np.zeros_like(values, dtype=float)
    lap[1:-1, 1:-1] = (
        values[:-2, 1:-1]
        + values[2:, 1:-1]
        + values[1:-1, :-2]
        + values[1:-1, 2:]
        - 4.0 * values[1:-1, 1:-1]
    ) / (dx * dx)
    return lap


def stability_factor(diffusivity: float, dt: float, dx: float) -> float:
    """The dimensionless factor D * dt / dx^2 that governs stability."""
    return diffusivity * dt / (dx * dx)


def is_stable(diffusivity: float, dt: float, dx: float) -> bool:
    """True when the explicit scheme is stable for these parameters."""
    return stability_factor(diffusivity, dt, dx) <= STABILITY_LIMIT_2D


def step(field: Field, diffusivity: float, dt: float) -> Field:
    """Advance the field by one explicit time step and return a new field.

    Interior cells are updated from the Laplacian; border cells are carried over
    unchanged (boundary conditions are applied separately by the solver). Raises
    ValueError if the time step would be unstable.
    """
    if diffusivity <= 0 or dt <= 0:
        raise ValueError("diffusivity and dt must be positive")
    if not is_stable(diffusivity, dt, field.dx):
        factor = stability_factor(diffusivity, dt, field.dx)
        raise ValueError(
            f"unstable time step: D*dt/dx^2 = {factor:.4f} exceeds the limit {STABILITY_LIMIT_2D}"
        )
    new_values = field.values.copy()
    lap = laplacian(field.values, field.dx)
    new_values[1:-1, 1:-1] += diffusivity * dt * lap[1:-1, 1:-1]
    return Field(new_values, field.dx)
