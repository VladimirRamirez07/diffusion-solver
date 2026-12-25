import numpy as np

from diffusion.benchmark import run_benchmark
from diffusion.field import Field
from diffusion.sequential import laplacian_loop, step_sequential
from diffusion.stepper import laplacian, step


def test_loop_laplacian_matches_vectorized() -> None:
    rng = np.random.default_rng(0)
    values = rng.standard_normal((12, 15))
    assert np.allclose(laplacian_loop(values, dx=0.5), laplacian(values, dx=0.5))


def test_sequential_step_matches_vectorized() -> None:
    f = Field.hot_center(16, 16, hot=1.0, fraction=0.3)
    a = step_sequential(f, diffusivity=1.0, dt=0.2)
    b = step(f, diffusivity=1.0, dt=0.2)
    assert np.allclose(a.values, b.values)


def test_benchmark_agrees_and_vectorized_is_faster() -> None:
    result = run_benchmark(size=48, steps=8)
    assert result.max_difference < 1e-9
    assert result.speedup > 1.0
