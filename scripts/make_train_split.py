"""Add a ``train`` split to splits/ami.json: every AMI scenario meeting outside the dev and test series.

Train, dev and test are split by team (series, e.g. ``ES2011`` = one team's four meetings), never by meeting:
a team's meetings share people and task. A meeting is kept only if it has a transcript and evidence links
(``dialogueActs.json`` and ``summlink.json``); non-scenario meetings (EN, IB, IN) are left out, as for dev and test.

Usage:
    uv run python scripts/make_train_split.py --data-root data/AMI
"""

import argparse
import json
from pathlib import Path

SPLIT_FILE = Path("splits/ami.json")
SCENARIO_PREFIXES = ("ES", "IS", "TS")
TRAIN_NOTE = (
    "train: every AMI scenario meeting (ES, IS, TS) whose series is in neither the official dev nor the official "
    "test set, and that has dialogueActs.json and summlink.json. Split by team, never by meeting. "
    "Built by scripts/make_train_split.py."
)


def series_of(meeting_id: str) -> str:
    """Series (team) of a meeting: ``ES2011b`` -> ``ES2011``."""
    return meeting_id[:6]


def series_set(meeting_ids: list[str]) -> set[str]:
    """The series of a list of meetings."""
    result: set[str] = set()
    for meeting_id in meeting_ids:
        result.add(series_of(meeting_id))
    return result


def train_meetings(data_root: Path, excluded_series: set[str]) -> list[str]:
    """Scenario meetings in ``data_root`` with a transcript and evidence links, outside ``excluded_series``."""
    meeting_ids: list[str] = []
    for folder in sorted(data_root.iterdir()):
        meeting_id = folder.name
        if not folder.is_dir() or not meeting_id.startswith(SCENARIO_PREFIXES):
            continue
        if series_of(meeting_id) in excluded_series:
            continue
        has_files = (folder / "dialogueActs.json").exists() and (folder / "summlink.json").exists()
        if not has_files:
            print(f"skipping {meeting_id}: no dialogueActs.json or summlink.json")
            continue
        meeting_ids.append(meeting_id)
    return meeting_ids


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/AMI"))
    args = parser.parse_args()

    splits = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    excluded = set(splits["_official_dev_series"]) | set(splits["_official_test_series"])
    train = train_meetings(args.data_root, excluded)

    train_series = series_set(train)
    for split in ("dev", "test"):
        overlap = train_series & series_set(splits[split])
        if overlap:
            raise RuntimeError(f"train shares series with {split}: {sorted(overlap)}")

    splits["_train_note"] = TRAIN_NOTE
    splits["train"] = train
    SPLIT_FILE.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    print(f"train: {len(train)} meetings, {len(train_series)} series -> {SPLIT_FILE}")


if __name__ == "__main__":
    main()
