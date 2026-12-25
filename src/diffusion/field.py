"""The scalar field on a 2D grid, with a few standard initial conditions.

The field stores its values in a NumPy array of shape (ny, nx): the first axis
is the row (y) and the second the column (x). All cells are square with spacing
``dx``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Field:
    """A scalar field (temperature or concentration) sampled on a square grid."""

    values: np.ndarray
    dx: float = 1.0

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError("field values must be a 2D array")
        if min(self.values.shape) < 3:
            raise ValueError("the grid must be at least 3x3")
        if self.dx <= 0:
            raise ValueError("dx must be positive")
        self.values = np.asarray(self.values, dtype=float)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape as (ny, nx)."""
        return self.values.shape

    @classmethod
    def uniform(cls, nx: int, ny: int, value: float = 0.0, dx: float = 1.0) -> Field:
        """A field with every cell set to the same value."""
        return cls(np.full((ny, nx), float(value)), dx)

    @classmethod
    def hot_center(
        cls,
        nx: int,
        ny: int,
        hot: float = 1.0,
        cold: float = 0.0,
        fraction: float = 0.25,
        dx: float = 1.0,
    ) -> Field:
        """A cold field with a hot square block in the middle.

        ``fraction`` is the side of the block as a fraction of the smaller grid
        dimension.
        """
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        values = np.full((ny, nx), float(cold))
        side = max(1, int(round(fraction * min(nx, ny))))
        y0 = (ny - side) // 2
        x0 = (nx - side) // 2
        values[y0 : y0 + side, x0 : x0 + side] = float(hot)
        return cls(values, dx)

    @classmethod
    def point_source(cls, nx: int, ny: int, amplitude: float = 1.0, dx: float = 1.0) -> Field:
        """A cold field with a single hot cell at the centre."""
        values = np.zeros((ny, nx))
        values[ny // 2, nx // 2] = float(amplitude)
        return cls(values, dx)

    def total(self) -> float:
        """Sum of all cell values (a proxy for total heat / mass)."""
        return float(self.values.sum())

    def copy(self) -> Field:
        """A deep copy of the field."""
        return Field(self.values.copy(), self.dx)
