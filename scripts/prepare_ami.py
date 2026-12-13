"""Copy the AMI corpus JSON files into one folder per meeting.

Source layout (one folder per file type):
    <src>/{dialogueActs,abstractive,extractive,summlink}/<meeting_id>.json
Target layout (one folder per meeting):
    <dst>/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json

Files are copied, never moved; the source is left untouched.

Usage:
    uv run python scripts/prepare_ami.py --src ../ami-corpus --dst data/AMI
"""

import argparse
import shutil
from pathlib import Path

FILE_TYPES = ("dialogueActs", "abstractive", "extractive", "summlink")


def prepare(src: Path, dst: Path) -> dict[str, list[str]]:
    """Copy every per-type JSON into ``dst/<meeting_id>/<type>.json``.

    Returns a mapping meeting_id -> list of file types that are missing for it.
    """
    if not src.is_dir():
        raise FileNotFoundError(f"AMI source folder not found: {src}")

    meeting_ids: set[str] = set()
    for file_type in FILE_TYPES:
        for path in (src / file_type).glob("*.json"):
            meeting_ids.add(path.stem)

    missing: dict[str, list[str]] = {}
    for meeting_id in sorted(meeting_ids):
        out_dir = dst / meeting_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for file_type in FILE_TYPES:
            source_file = src / file_type / f"{meeting_id}.json"
            if source_file.exists():
                shutil.copy2(source_file, out_dir / f"{file_type}.json")
            else:
                missing.setdefault(meeting_id, []).append(file_type)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="AMI corpus root (by-type layout)")
    parser.add_argument("--dst", type=Path, default=Path("data/AMI"), help="output root (per-meeting layout)")
    args = parser.parse_args()

    missing = prepare(args.src, args.dst)
    n_meetings = 0
    for path in args.dst.iterdir():
        if path.is_dir():
            n_meetings += 1
    print(f"{n_meetings} meeting folders in {args.dst}")
    for meeting_id, file_types in missing.items():
        print(f"  {meeting_id}: missing {', '.join(file_types)}")


if __name__ == "__main__":
    main()
