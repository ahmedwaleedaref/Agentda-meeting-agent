"""Score a prediction run against gold annotations.

Usage:
    uv run python scripts/score.py --run runs/<run_id> --judge-config configs/judge_v001.yaml

Reads ``predictions/`` and gold, writes ``matches/<meeting_id>.json`` (final pairs and
per-pair evidence scores) and ``metrics.json``. Never calls the extraction model,
so scoring can change without re-running predictions.
"""

import argparse


def parse_args() -> argparse.Namespace:
    """Command-line arguments: ``--run`` and ``--judge-config`` (both required)."""
    raise NotImplementedError


def main() -> None:
    """Entry point."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
