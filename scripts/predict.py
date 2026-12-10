"""Run a pipeline over a dataset split and write predictions.

Usage:
    uv run python scripts/predict.py --config configs/standard_ami_test.yaml [--run runs/<run_id>]

Creates ``runs/<run_id>/`` (or resumes ``--run``), then for each meeting in the split:
load it, run the pipeline, write ``predictions/<meeting_id>.json`` and ``pred_info/<meeting_id>.json``.
Meetings whose prediction file already exists are skipped. Writes ``meta.json`` at the end.
"""

import argparse


def parse_args() -> argparse.Namespace:
    """Command-line arguments: ``--config`` (required), ``--run`` (optional, resume a run)."""
    raise NotImplementedError


def main() -> None:
    """Entry point."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
