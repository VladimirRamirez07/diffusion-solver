# Roadmap

The solver is built in small, verifiable phases. Each phase ends with passing
tests and a commit; feature phases are developed on their own branch and merged
through a pull request.

- [x] Phase 0 - Foundation: tooling (NumPy, pytest, ruff), project layout, the
      stability limit and CI.
- [ ] Phase 1 - Grid and boundary conditions: the scalar field, its initial
      conditions, and Dirichlet / Neumann boundaries, with tests.
- [ ] Phase 2 - Explicit step: one FTCS finite-difference time step, with a
      stability guard, with tests.
- [ ] Phase 3 - Solver: run many steps applying boundary conditions, reaching a
      steady state (Dirichlet) or conserving total mass (Neumann).
- [x] Phase 4 - Visualization: heatmaps over time and an animation of the diffusion.
- [ ] Phase 5 - Performance: sequential (Python loops) vs vectorized NumPy
      stencil, with a benchmark.
- [ ] Phase 6 - Polish: CLI, reproducible runs, documentation and a README gallery.
