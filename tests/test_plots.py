from diffusion.field import Field
from diffusion.plots import animate, plot_heatmaps
from diffusion.solver import Boundary, solve


def _run():
    f = Field.hot_center(11, 11, hot=1.0, fraction=0.3)
    return solve(f, diffusivity=1.0, dt=0.2, steps=20, boundary=Boundary.NEUMANN, snapshot_every=5)


def test_plot_heatmaps_writes_file(tmp_path) -> None:
    result = _run()
    out = tmp_path / "heatmaps.png"
    plot_heatmaps(result.snapshots, result.times, str(out), title="Diffusion")
    assert out.exists() and out.stat().st_size > 0


def test_animate_writes_gif(tmp_path) -> None:
    result = _run()
    out = tmp_path / "diffusion.gif"
    animate(result.snapshots, result.times, str(out), fps=8)
    assert out.exists() and out.stat().st_size > 0


def test_plot_requires_snapshots(tmp_path) -> None:
    import pytest

    with pytest.raises(ValueError):
        plot_heatmaps([], [], str(tmp_path / "x.png"))
    with pytest.raises(ValueError):
        animate([], [], str(tmp_path / "x.gif"))
