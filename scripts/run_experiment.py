"""CLI: run or resume an experiment from a YAML config."""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config
from src.pipeline import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment YAML.")
    parser.add_argument("--n-examples", type=int, default=None,
                        help="Override n_examples (smoke test).")
    parser.add_argument("--run-dir", default=None,
                        help="Override output directory.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start from scratch, discarding previous results.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.n_examples is not None:
        config.data.n_examples = args.n_examples
    if args.run_dir is not None:
        config.experiment.run_dir = args.run_dir

    runner = ExperimentRunner(config)
    df = runner.run(resume=not args.no_resume)
    print(f"Done. {len(df)} questions processed.")


if __name__ == "__main__":
    main()
