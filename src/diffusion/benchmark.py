"""Time the vectorized FTCS step against the plain-Python reference.

Both run the same number of steps on the same grid with insulated (Neumann)
boundaries, and the results are compared to confirm they agree before reporting
the speedup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from diffusion.boundaries import apply_neumann
from diffusion.field import Field
from diffusion.sequential import step_sequential
from diffusion.stepper import step


@dataclass
class BenchmarkResult:
    """Timing and agreement for one grid size."""

    size: int
    steps: int
    sequential_seconds: float
    vectorized_seconds: float
    speedup: float
    max_difference: float


def _run(step_fn, field: Field, diffusivity: float, dt: float, steps: int) -> Field:
    current = field.copy()
    for _ in range(steps):
        current = step_fn(current, diffusivity, dt)
        apply_neumann(current.values)
    return current


def run_benchmark(
    size: int = 64, steps: int = 20, diffusivity: float = 1.0, dt: float = 0.2
) -> BenchmarkResult:
    """Run both implementations on a size x size grid and compare them."""
    field = Field.hot_center(size, size, hot=1.0, fraction=0.3)

    t0 = time.perf_counter()
    seq_field = _run(step_sequential, field, diffusivity, dt, steps)
    sequential_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    vec_field = _run(step, field, diffusivity, dt, steps)
    vectorized_seconds = time.perf_counter() - t0

    max_difference = float(np.max(np.abs(seq_field.values - vec_field.values)))
    speedup = sequential_seconds / vectorized_seconds if vectorized_seconds > 0 else float("inf")
    return BenchmarkResult(
        size=size,
        steps=steps,
        sequential_seconds=sequential_seconds,
        vectorized_seconds=vectorized_seconds,
        speedup=speedup,
        max_difference=max_difference,
    )


def main() -> None:
    """Print a small benchmark table across several grid sizes."""
    print(
        f"{'size':>6} {'steps':>6} {'seq (s)':>10} {'vec (s)':>10} {'speedup':>9} {'max diff':>10}"
    )
    for size in (32, 64, 128):
        r = run_benchmark(size=size, steps=30)
        print(
            f"{r.size:>6} {r.steps:>6} {r.sequential_seconds:>10.4f} "
            f"{r.vectorized_seconds:>10.4f} {r.speedup:>8.1f}x {r.max_difference:>10.2e}"
        )


if __name__ == "__main__":
    main()
