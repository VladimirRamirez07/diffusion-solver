"""Entry point: a placeholder until the solver CLI is built."""

from diffusion.constants import DEFAULT_DIFFUSIVITY, max_stable_dt


def main() -> None:
    dt = max_stable_dt(DEFAULT_DIFFUSIVITY, 1.0)
    print(
        "2D diffusion solver (explicit finite differences). "
        f"Default D = {DEFAULT_DIFFUSIVITY}, max stable dt on a unit grid = {dt}."
    )


if __name__ == "__main__":
    main()
