# diffusion-solver

A 2D diffusion (heat) equation solver written from scratch in Python with NumPy,
using the explicit finite-difference method. Built incrementally with a clean
software development lifecycle: tested increments, continuous integration and a
documented roadmap.

This is the fourth in a series of computational-science projects (after a ray
tracer, a CHIP-8 emulator and an Ising model), covering numerical methods for
partial differential equations.

## About the problem

The diffusion equation, du/dt = D (d2u/dx2 + d2u/dy2), describes how heat or a
concentration spreads out over time. On a grid, the spatial derivatives are
approximated by finite differences and the field is stepped forward in time with
the explicit FTCS scheme, which is stable only when D*dt/dx^2 <= 1/4.

## Status

Phase 0 - Foundation. Tooling (NumPy, pytest, ruff), project structure, the
stability limit and CI are in place.

## Requirements

- Python 3.10 or newer

## Getting started

    pip install -e ".[dev]"
    python -m diffusion     # prints the scheme's stability limit

Other tasks:

    pytest                  # run the test suite
    ruff check .            # lint
    ruff format .           # format

## Roadmap

See `docs/ROADMAP.md`.

## License

MIT. See `LICENSE`.
