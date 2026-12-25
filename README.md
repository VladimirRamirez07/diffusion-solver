# diffusion-solver

A 2D diffusion (heat) equation solver written from scratch in Python with NumPy,
using the explicit finite-difference method. Built incrementally with a clean
software development lifecycle: tested increments, continuous integration and a
documented roadmap.

This is the fourth in a series of computational-science projects (after a ray
tracer, a CHIP-8 emulator and an Ising model), covering numerical methods for
partial differential equations.

## Gallery

A hot block spreading under insulated (Neumann) boundaries. The total heat is
conserved, so the field never cools, it only evens out:

![Diffusion heatmaps over time](docs/images/heatmaps.png)

![Diffusion animation](docs/images/diffusion.gif)

The same block with cold held (Dirichlet) boundaries, where heat drains out
through the edges until the whole field cools:

![Dirichlet decay](docs/images/dirichlet-decay.png)

## About the problem

The diffusion equation, du/dt = D (d2u/dx2 + d2u/dy2), describes how heat or a
concentration spreads out over time. On a grid, the spatial derivatives are
approximated by a 5-point finite-difference stencil and the field is stepped
forward in time with the explicit FTCS scheme, which is stable only when
D*dt/dx^2 <= 1/4.

Two boundary conditions are supported:

- Dirichlet: the border is held at a fixed value, so the field relaxes toward a
  steady state.
- Neumann: the border is insulated (zero flux), so the total heat in the
  interior is conserved while the field homogenizes.

## Requirements

- Python 3.10 or newer

## Getting started

    pip install -e ".[dev]"

## Usage from Python

    from diffusion.field import Field
    from diffusion.solver import solve, Boundary

    field = Field.hot_center(81, 81, hot=1.0, fraction=0.28)
    result = solve(
        field,
        diffusivity=1.0,
        dt=0.2,
        steps=1000,
        boundary=Boundary.NEUMANN,
        snapshot_every=10,
    )
    print(result.field.total())

## Development

    pytest                  # run the test suite
    ruff check .            # lint
    ruff format .           # format

## Roadmap

See `docs/ROADMAP.md`.

## License

MIT. See `LICENSE`.
