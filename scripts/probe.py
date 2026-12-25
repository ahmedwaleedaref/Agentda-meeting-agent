"""Run a position test (task F) and score it.

Usage:
    uv run python scripts/probe.py --config tasks/F-p2-position-tests/experiments/<exp>/config.yaml
    uv run python scripts/probe.py --config <config> --dry-run     # no model: only writes prompts to read

Writes ``runs/<run_id>/``: config.yaml, meta.json, answers/<meeting_id>.json and summary.json.
If a run is interrupted, start it again: answers already given come from the LLM cache.
Refuses to run on a dirty git tree unless ``--allow-dirty`` is passed.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from agentda.llm.client import Message, cache_key, chat
from agentda.loaders.ami import load_meeting, load_split
from agentda.probe import ProbeConfig, build_questions, label_answer, load_probe_config, load_token_counter, summarise
from agentda.runs import check_clean_tree, file_hash, git_info, make_pred_run_id, now_iso, task_and_experiment, write_json


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="probe config YAML")
    parser.add_argument("--dry-run", action="store_true", help="write the prompts, call no model")
    parser.add_argument("--allow-dirty", action="store_true", help="allow running on a dirty git tree")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="where run folders are created")
    return parser.parse_args()


def all_questions(cfg: ProbeConfig) -> list[dict[str, Any]]:
    """The questions for every meeting of the split."""
    if cfg.dataset.split == "test":
        raise ValueError("position tests run on dev meetings only, never on the test split")
    count_tokens = load_token_counter(cfg.probe)
    template = Path(cfg.probe.prompt).read_text(encoding="utf-8")
    questions: list[dict[str, Any]] = []
    for meeting_id in load_split(cfg.dataset.split_file, cfg.dataset.split):
        meeting = load_meeting(Path(cfg.dataset.root) / meeting_id)
        found = build_questions(meeting, cfg.probe, template, count_tokens)
        print(f"{meeting_id}: {len(found)} questions")
        questions.extend(found)
    if not questions:
        raise RuntimeError("no questions: every meeting is too short for this config")
    return questions


def write_prompts(questions: list[dict[str, Any]], folder: Path) -> None:
    """Write each prompt with its expected answer, to be read by a person."""
    folder.mkdir(parents=True, exist_ok=True)
    for q in questions:
        name = f"{q['meeting_id']}_{q['window_tokens']}_{q['position']}_{q['short_id']}.txt"
        header = f"expected answer: {q['target']}\nreal position: {q['actual_position']}\n{'=' * 80}\n"
        (folder / name).write_text(header + q["prompt"], encoding="utf-8")
    print(f"{len(questions)} prompts -> {folder}")


def ask(question: dict[str, Any], cfg: ProbeConfig) -> dict[str, Any]:
    """Ask one question and label the answer. The full prompt is in ``.cache/llm/<cache_key>.json``."""
    messages: list[Message] = [{"role": "user", "content": question["prompt"]}]
    answer, usage = chat(messages, cfg.llm)
    record = dict(question)
    del record["prompt"], record["texts"]
    record["answer"] = answer
    record.update(label_answer(answer, question["short_id"], question["texts"]))
    record["usage"] = usage
    record["cache_key"] = cache_key(messages, cfg.llm)
    return record


def print_summary(summaries: list[dict[str, Any]]) -> None:
    """Print the scores of every window size."""
    for summary in summaries:
        verdict = "PASS" if summary["passed"] else "FAIL"
        print(f"\n{summary['window_tokens']} tokens: {summary['exact']:.1%} exact of {summary['n']}, {verdict}")
        for row in summary["by_position"]:
            print(f"  position {row['position']}: {row['exact']:.1%} of {row['n']}")
        print(f"  best-worst gap: {summary['gap']:.1%} | labels: {summary['labels']}")


def main() -> None:
    """Entry point."""
    args = parse_args()
    cfg = load_probe_config(args.config)
    task, experiment = task_and_experiment(args.config)
    name = experiment or cfg.name
    if args.dry_run:
        write_prompts(all_questions(cfg), args.runs_root / f"dry_{name}")
        return

    git = git_info()
    check_clean_tree(git, args.allow_dirty)
    questions = all_questions(cfg)

    now = datetime.now()
    run_id = make_pred_run_id(name, cfg.llm.model, now)
    run_dir = args.runs_root / run_id
    run_dir.mkdir(parents=True)  # fails if it exists: a run folder is never overwritten
    shutil.copyfile(args.config, run_dir / "config.yaml")  # model, hardware, split and data version are in here
    meta = {
        "run_id": run_id,
        "status": "running",
        "task": task,
        "experiment": experiment,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "prompt_path": cfg.probe.prompt,
        "prompt_hash": file_hash(cfg.probe.prompt),
        "started_at": now_iso(now),
    }
    write_json(run_dir / "meta.json", meta)

    records: list[dict[str, Any]] = []
    answers: dict[str, list[dict[str, Any]]] = {}
    totals = {"n_questions": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0}
    totals.update({"cache_hits": 0, "cut_off_answers": 0})
    for question in questions:
        record = ask(question, cfg)
        records.append(record)
        meeting_id = question["meeting_id"]
        answers.setdefault(meeting_id, []).append(record)
        write_json(run_dir / "answers" / f"{meeting_id}.json", answers[meeting_id])

        usage = record["usage"]
        totals["n_questions"] += 1
        totals["prompt_tokens"] += usage["prompt_tokens"]
        totals["completion_tokens"] += usage["completion_tokens"]
        totals["latency_s"] = round(totals["latency_s"] + usage["latency_s"], 3)
        totals["cache_hits"] += int(usage["cache_hit"])
        totals["cut_off_answers"] += int(usage["finish_reason"] == "length")
        print(f"[{len(records)}/{len(questions)}] {meeting_id} {question['short_id']}: {record['label']}")

    summaries = summarise(records, cfg.probe.pass_overall, cfg.probe.pass_position)
    write_json(run_dir / "summary.json", summaries)
    meta.update(totals)
    meta["status"] = "finished"
    meta["finished_at"] = now_iso()
    write_json(run_dir / "meta.json", meta)
    print_summary(summaries)
    print(f"\ndone: {totals['cut_off_answers']} answers cut off -> {run_dir}")


if __name__ == "__main__":
    main()
