"""Run weighted pinn on the parabolic benchmark."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared.cli import run


if __name__ == "__main__":
    run("parabolic", "vanilla_weighted")
