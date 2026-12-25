"""A plain-Python (un-vectorized) reference implementation of the FTCS step.

This mirrors ``diffusion.stepper`` but computes the Laplacian with explicit
nested loops instead of NumPy slicing. It exists to show the correctness of the
vectorized version against an obvious implementation, and to measure how much
the vectorization buys (see ``diffusion.benchmark``).
"""

from __future__ import annotations

import numpy as np

from diffusion.field import Field
from diffusion.stepper import is_stable


def laplacian_loop(values: np.ndarray, dx: float) -> np.ndarray:
    """5-point Laplacian computed cell by cell with Python loops."""
    ny, nx = values.shape
    lap = np.zeros_like(values, dtype=float)
    inv = 1.0 / (dx * dx)
    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            lap[i, j] = (
                values[i - 1, j]
                + values[i + 1, j]
                + values[i, j - 1]
                + values[i, j + 1]
                - 4.0 * values[i, j]
            ) * inv
    return lap


def step_sequential(field: Field, diffusivity: float, dt: float) -> Field:
    """One FTCS step using the loop-based Laplacian; same guard as the fast path."""
    if diffusivity <= 0 or dt <= 0:
        raise ValueError("diffusivity and dt must be positive")
    if not is_stable(diffusivity, dt, field.dx):
        raise ValueError("unstable time step")
    new_values = field.values.copy()
    lap = laplacian_loop(field.values, field.dx)
    new_values[1:-1, 1:-1] += diffusivity * dt * lap[1:-1, 1:-1]
    return Field(new_values, field.dx)
