"""Command-line interface for running and visualizing a diffusion simulation.

Examples:

    python -m diffusion --size 81 --steps 1000 --boundary neumann \\
        --output run.png --animate run.gif
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from diffusion.constants import DEFAULT_DIFFUSIVITY
from diffusion.field import Field
from diffusion.solver import Boundary, solve


def _make_initial(name: str, size: int, fraction: float) -> Field:
    if name == "hot-center":
        return Field.hot_center(size, size, hot=1.0, cold=0.0, fraction=fraction)
    if name == "point-source":
        return Field.point_source(size, size, amplitude=1.0)
    if name == "uniform":
        return Field.uniform(size, size, value=1.0)
    raise ValueError(f"unknown initial condition: {name}")


def _pick_frames(snapshots: list, times: list, count: int) -> tuple[list, list]:
    if count >= len(snapshots):
        return snapshots, times
    step = (len(snapshots) - 1) / (count - 1) if count > 1 else 0
    idx = sorted({round(i * step) for i in range(count)})
    return [snapshots[i] for i in idx], [times[i] for i in idx]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffusion",
        description="Solve the 2D diffusion equation with explicit finite differences.",
    )
    parser.add_argument("--size", type=int, default=81, help="grid size (size x size)")
    parser.add_argument("--steps", type=int, default=1000, help="number of time steps")
    parser.add_argument("--dt", type=float, default=0.2, help="time step")
    parser.add_argument(
        "--diffusivity", type=float, default=DEFAULT_DIFFUSIVITY, help="diffusion coefficient D"
    )
    parser.add_argument(
        "--boundary",
        choices=[b.value for b in Boundary],
        default=Boundary.NEUMANN.value,
        help="boundary condition",
    )
    parser.add_argument(
        "--boundary-value", type=float, default=0.0, help="held value for Dirichlet boundaries"
    )
    parser.add_argument(
        "--initial",
        choices=["hot-center", "point-source", "uniform"],
        default="hot-center",
        help="initial condition",
    )
    parser.add_argument(
        "--fraction", type=float, default=0.28, help="hot-block side as a fraction of the grid"
    )
    parser.add_argument("--frames", type=int, default=5, help="snapshot frames for the heatmap")
    parser.add_argument("--output", type=str, default=None, help="path for the heatmap PNG")
    parser.add_argument("--animate", type=str, default=None, help="path for an animated GIF")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    boundary = Boundary(args.boundary)

    field = _make_initial(args.initial, args.size, args.fraction)
    start_interior = field.values[1:-1, 1:-1].sum()

    need_snapshots = bool(args.output or args.animate)
    snapshot_every = max(1, args.steps // 50) if need_snapshots else 0

    result = solve(
        field,
        diffusivity=args.diffusivity,
        dt=args.dt,
        steps=args.steps,
        boundary=boundary,
        boundary_value=args.boundary_value,
        snapshot_every=snapshot_every,
    )

    end_interior = result.field.values[1:-1, 1:-1].sum()
    print(
        f"Ran {args.steps} steps on a {args.size}x{args.size} grid ({boundary.value} boundaries)."
    )
    print(f"  interior heat: start = {start_interior:.4f}, end = {end_interior:.4f}")
    print(f"  final max value: {result.field.values.max():.4f}")

    if args.output or args.animate:
        from diffusion.plots import animate, plot_heatmaps

        if args.output:
            snaps, times = _pick_frames(result.snapshots, result.times, args.frames)
            plot_heatmaps(snaps, times, args.output, title="2D diffusion")
            print(f"  heatmap written to {args.output}")
        if args.animate:
            animate(result.snapshots, result.times, args.animate)
            print(f"  animation written to {args.animate}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
