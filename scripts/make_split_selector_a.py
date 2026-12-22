"""Build ``splits/ami_selector_a.json``: train / dev / test meetings for the S1 selector, split by team.

- test  = the ``test`` list of ``splits/ami.json`` (unchanged).
- dev   = the official AMI dev scenario teams (5 teams x 4 meetings).
- train = every other scenario meeting (ES, IS, TS) that has dialogueActs.json and summlink.json.
A team (e.g. ES2002) has 4 meetings (a-d) with the same people and task, so a team is never split.

Usage:
    uv run python scripts/make_split_selector_a.py
"""

import json
from pathlib import Path

from agentda.loaders.ami import load_split

DATA = Path("data/AMI")
SOURCE_SPLIT = Path("splits/ami.json")
OUT = Path("splits/ami_selector_a.json")
# Official AMI full-corpus partition, dev set (SB), scenario series only; IB has no summlink.
DEV_TEAMS = ("ES2003", "ES2011", "IS1008", "TS3004", "TS3006")
SCENARIO_PREFIXES = ("ES", "IS", "TS")


def team_of(meeting_id: str) -> str:
    """The team (AMI series) of a meeting: ``ES2002a`` -> ``ES2002``."""
    return meeting_id[:-1]


def has_gold(folder: Path) -> bool:
    """True if the meeting has a transcript and evidence links."""
    return (folder / "dialogueActs.json").exists() and (folder / "summlink.json").exists()


def build_split(data: Path, test: list[str]) -> dict[str, list[str]]:
    """Assign every usable scenario meeting in ``data`` to train or dev; ``test`` is kept as given."""
    test_teams: set[str] = set()
    for meeting_id in test:
        test_teams.add(team_of(meeting_id))

    train: list[str] = []
    dev: list[str] = []
    for folder in sorted(data.iterdir()):
        meeting_id = folder.name
        team = team_of(meeting_id)
        if not meeting_id.startswith(SCENARIO_PREFIXES) or not has_gold(folder) or team in test_teams:
            continue
        if team in DEV_TEAMS:
            dev.append(meeting_id)
        else:
            train.append(meeting_id)
    return {"train": train, "dev": dev, "test": list(test)}


def check_no_shared_team(split: dict[str, list[str]]) -> None:
    """Raise ``ValueError`` if a team appears in more than one split."""
    owner: dict[str, str] = {}
    for name, meeting_ids in split.items():
        for meeting_id in meeting_ids:
            team = team_of(meeting_id)
            if owner.get(team, name) != name:
                raise ValueError(f"team {team} is in both {owner[team]} and {name}")
            owner[team] = name


def main() -> None:
    """Build, check and write the split."""
    split = build_split(DATA, load_split(SOURCE_SPLIT, "test"))
    check_no_shared_team(split)
    out = {
        "_note": "Built by scripts/make_split_selector_a.py. Split by team. dev = official AMI dev scenario "
        "teams; train = every other scenario meeting with dialogueActs and summlink; test = splits/ami.json test.",
        "train": split["train"],
        "dev": split["dev"],
        "test": split["test"],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name in ("train", "dev", "test"):
        teams: set[str] = set()
        for meeting_id in split[name]:
            teams.add(team_of(meeting_id))
        print(f"{name}: {len(split[name])} meetings, {len(teams)} teams")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
