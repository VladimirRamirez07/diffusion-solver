"""Boundary conditions applied to the border cells of a field, in place.

Both functions mutate the border ring of the ``values`` array directly, so the
solver can call them after each time step without allocating a new array.
"""

from __future__ import annotations

import numpy as np


def apply_dirichlet(values: np.ndarray, value: float = 0.0) -> None:
    """Fix the border cells to a constant value (a held temperature)."""
    values[0, :] = value
    values[-1, :] = value
    values[:, 0] = value
    values[:, -1] = value


def apply_neumann(values: np.ndarray) -> None:
    """Zero-flux (insulated) border: copy each edge's inner neighbour outward.

    Setting each border cell equal to its interior neighbour makes the gradient
    across the boundary zero, so no heat flows in or out.
    """
    values[0, :] = values[1, :]
    values[-1, :] = values[-2, :]
    values[:, 0] = values[:, 1]
    values[:, -1] = values[:, -2]
