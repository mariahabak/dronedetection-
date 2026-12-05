"""
Drone or Bird? - Mariah Habak (273074), Programming for AI and ML, ESIB-USJ.

One command reruns an experiment:
    python -m dronebird.run --config configs/main.json
No logic here: read the configuration, build the Experiment, call it.
"""
from __future__ import annotations

import argparse

from .config import ExperimentConfig
from .experiment import Experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a Drone-or-Bird experiment from a JSON file")
    parser.add_argument("--config", required=True, help="path to a JSON file in configs/")
    args = parser.parse_args(argv)
    Experiment(ExperimentConfig.from_json(args.config)).run()


if __name__ == "__main__":
    main()
