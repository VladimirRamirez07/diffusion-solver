"""Constants and the stability limit for the explicit finite-difference solver.

The 2D diffusion (heat) equation

    du/dt = D (d2u/dx2 + d2u/dy2)

is solved here with the explicit FTCS scheme (forward in time, centered in
space). That scheme is only stable when the dimensionless factor D*dt/dx^2 stays
at or below 1/4 on a uniform grid; larger time steps blow up.
"""

#: Default diffusion coefficient.
DEFAULT_DIFFUSIVITY: float = 1.0

#: Stability limit of the explicit 2D FTCS scheme: D*dt/dx^2 <= 1/4.
STABILITY_LIMIT_2D: float = 0.25


def max_stable_dt(diffusivity: float, dx: float) -> float:
    """Return the largest stable time step for spacing dx: dt = dx^2 / (4 D)."""
    if diffusivity <= 0 or dx <= 0:
        raise ValueError("diffusivity and dx must be positive")
    return STABILITY_LIMIT_2D * dx * dx / diffusivity
