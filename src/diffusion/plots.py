"""Visualize a diffusion run as heatmaps over time and as an animation.

Uses Matplotlib's non-interactive Agg backend so figures render without a
display. ``plot_heatmaps`` draws a row of snapshots at chosen times;
``animate`` writes an animated GIF of the whole run.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402


def _value_range(snapshots: Sequence[np.ndarray]) -> tuple[float, float]:
    vmin = min(float(s.min()) for s in snapshots)
    vmax = max(float(s.max()) for s in snapshots)
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def plot_heatmaps(
    snapshots: Sequence[np.ndarray],
    times: Sequence[float],
    path: str,
    cmap: str = "inferno",
    title: str | None = None,
) -> str:
    """Draw the snapshots as a row of heatmaps sharing one color scale."""
    if not snapshots:
        raise ValueError("need at least one snapshot")
    n = len(snapshots)
    vmin, vmax = _value_range(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n, 3.0))
    if n == 1:
        axes = [axes]
    im = None
    for ax, snap, t in zip(axes, snapshots, times, strict=False):
        im = ax.imshow(snap, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(f"t = {t:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def animate(
    snapshots: Sequence[np.ndarray],
    times: Sequence[float],
    path: str,
    cmap: str = "inferno",
    fps: int = 12,
    title: str | None = None,
) -> str:
    """Write an animated GIF stepping through the snapshots."""
    if not snapshots:
        raise ValueError("need at least one snapshot")
    vmin, vmax = _value_range(snapshots)
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    im = ax.imshow(snapshots[0], cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    label = ax.set_title(f"t = {times[0]:.2f}")
    if title:
        fig.suptitle(title)

    def update(i: int):
        im.set_data(snapshots[i])
        label.set_text(f"t = {times[i]:.2f}")
        return im, label

    anim = FuncAnimation(fig, update, frames=len(snapshots), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
