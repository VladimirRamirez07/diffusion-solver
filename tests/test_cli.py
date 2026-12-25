import pytest

from diffusion.cli import main


def test_cli_prints_summary(capsys) -> None:
    code = main(["--size", "11", "--steps", "20", "--boundary", "neumann"])
    assert code == 0
    out = capsys.readouterr().out
    assert "interior heat" in out


def test_cli_writes_heatmap(tmp_path) -> None:
    out = tmp_path / "run.png"
    main(["--size", "11", "--steps", "20", "--output", str(out), "--frames", "3"])
    assert out.exists() and out.stat().st_size > 0


def test_cli_writes_gif(tmp_path) -> None:
    out = tmp_path / "run.gif"
    main(["--size", "11", "--steps", "20", "--animate", str(out)])
    assert out.exists() and out.stat().st_size > 0


def test_cli_rejects_bad_boundary() -> None:
    with pytest.raises(SystemExit):
        main(["--boundary", "periodic"])
