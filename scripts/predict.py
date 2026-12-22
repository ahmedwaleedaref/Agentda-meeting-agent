"""Run a pipeline over a dataset split and write predictions.

Usage:
    uv run python scripts/predict.py --config configs/base/standard_ami.yaml
    uv run python scripts/predict.py --config tasks/<task>/experiments/<exp>/config.yaml
    uv run python scripts/predict.py --run runs/<pred_run_id>          # resume an interrupted run

A new run creates ``runs/<pred_run_id>/`` with a copy of the config and ``meta.json``
(status "running"). For each meeting in the split it writes ``predictions/<meeting_id>.json`` and
``pred_info/<meeting_id>.json``; meetings whose prediction file already exists are skipped.
At the end ``meta.json`` gets the totals (tokens, latency, cache hits, failures).

Refuses to run on a dirty git tree unless ``--allow-dirty`` is passed.
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from agentda.loaders.ami import load_meeting, load_split
from agentda.pipelines import p2_ledger, standard
from agentda.runs import (
    RunConfig,
    check_clean_tree,
    config_name,
    create_run_dir,
    finish_meta,
    git_info,
    load_run_config,
    make_pred_run_id,
    prompt_hashes,
    read_json,
    start_meta,
    write_json,
)


def parse_args() -> argparse.Namespace:
    """Command-line arguments: ``--config`` (new run) or ``--run`` (resume), ``--allow-dirty``, ``--runs-root``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="run config YAML (starts a new run)")
    mode.add_argument("--run", type=Path, help="existing run folder to resume")
    parser.add_argument("--allow-dirty", action="store_true", help="allow running on a dirty git tree")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="where run folders are created")
    return parser.parse_args()


def start_new_run(config_path: Path, runs_root: Path, git: dict[str, Any], allow_dirty: bool) -> tuple[Path, RunConfig]:
    """Create the run folder and write the initial meta.json. Returns ``(run_dir, cfg)``."""
    cfg = load_run_config(config_path)
    now = datetime.now()
    run_id = make_pred_run_id(config_name(config_path, cfg), cfg.llm.model, now)
    run_dir = create_run_dir(runs_root, run_id, config_path)
    meta = start_meta(cfg, run_id, config_path, git, allow_dirty, now)
    write_json(run_dir / "meta.json", meta)
    print(f"new run: {run_dir}")
    return run_dir, cfg


def resume_run(run_dir: Path, git: dict[str, Any]) -> RunConfig:
    """Load a run's saved config and check that code and prompt have not changed since it started."""
    meta = read_json(run_dir / "meta.json")
    cfg = load_run_config(run_dir / "config.yaml")
    if meta["git_commit"] != git["commit"]:
        raise RuntimeError(
            f"cannot resume {run_dir}: it started at commit {meta['git_commit']}, current commit is {git['commit']}"
        )
    started_with = meta.get("prompt_hashes", {cfg.pipeline.prompt: meta["prompt_hash"]})  # older runs: one prompt
    for path, current_hash in prompt_hashes(cfg.pipeline).items():
        if started_with.get(path) != current_hash:
            raise RuntimeError(f"cannot resume {run_dir}: prompt file {path} changed since the run started")
    print(f"resuming run: {run_dir}")
    return cfg


def run_pipeline(meeting_folder: Path, cfg: RunConfig) -> tuple[Any, dict[str, Any]]:
    """Run the configured pipeline on one meeting folder."""
    meeting = load_meeting(meeting_folder)
    if cfg.pipeline.name == "standard":
        return standard.run(meeting, cfg)
    elif cfg.pipeline.name == "p2_ledger":
        return p2_ledger.run(meeting, cfg)
    raise ValueError(f"unknown pipeline: {cfg.pipeline.name!r}")


def main() -> None:
    """Entry point."""
    args = parse_args()
    git = git_info()
    check_clean_tree(git, args.allow_dirty)

    if args.config is not None:
        run_dir, cfg = start_new_run(args.config, args.runs_root, git, args.allow_dirty)
    else:
        run_dir = args.run
        cfg = resume_run(run_dir, git)

    meeting_ids = load_split(cfg.dataset.split_file, cfg.dataset.split)
    root = Path(cfg.dataset.root)
    for number, meeting_id in enumerate(meeting_ids, start=1):
        pred_path = run_dir / "predictions" / f"{meeting_id}.json"
        if pred_path.exists():
            print(f"[{number}/{len(meeting_ids)}] {meeting_id}: already predicted, skipping")
            continue
        ann, info = run_pipeline(root / meeting_id, cfg)
        info["meeting_id"] = meeting_id
        write_json(run_dir / "pred_info" / f"{meeting_id}.json", info)
        write_json(pred_path, ann.model_dump())
        print(f"[{number}/{len(meeting_ids)}] {meeting_id}: {len(info['failures'])} failures")

    pred_infos: dict[str, dict[str, Any]] = {}
    for meeting_id in meeting_ids:
        info_path = run_dir / "pred_info" / f"{meeting_id}.json"
        if info_path.exists():
            pred_infos[meeting_id] = read_json(info_path)
    meta = read_json(run_dir / "meta.json")
    meta = finish_meta(meta, pred_infos, n_expected=len(meeting_ids))
    write_json(run_dir / "meta.json", meta)
    print(f"done: {meta['status']}, {meta['n_meetings']} meetings, {meta['n_failures']} failures -> {run_dir}")


if __name__ == "__main__":
    main()
