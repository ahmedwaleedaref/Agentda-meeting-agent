"""Error analysis of selector runs on one split (read-only: prints a report, writes nothing).

Usage:
    uv run --extra selector python scripts/analyze_selector.py --split dev \
        --run runs/<run_id_seed42> --run runs/<run_id_seed43> --run runs/<run_id_seed44> \
        --review ES2011b --review IS1008d --review TS3004b

For every run: the threshold reaching ``--target-recall`` (and ``--extra-recall``) on the split, then
1. evidence and recall by utterance length,
2. trivial baselines (random, position, length) against the model: AP and recall at fixed budgets,
3. the model's AP inside each length bin,
4. kept / dropped acts that are not gold evidence but are in AMI's extractive summary,
5. labels inside split sentences (labels only, on ``--split`` and on ``--label-split``),
6. sharing the highest score inside each split sentence,
7. gold-item coverage per meeting,
8. a lower threshold against keeping the neighbours of kept acts,
9. per-item detail for each ``--review`` meeting.
Means are over the runs. The thresholds are picked on the same split they are measured on.
"""

import argparse
import json
import random
import statistics
from pathlib import Path

from agentda.loaders.ami import load_ann, load_split
from agentda.schema.meeting_ann import ITEM_TYPES
from agentda.selector.analysis import (
    LENGTH_BINS,
    chain_max,
    expand,
    item_coverage,
    length_bin,
    sentence_chains,
    threshold_for_fraction,
)
from agentda.selector.data import MeetingExample, load_examples
from agentda.selector.metrics import MeetingScores, average_precision, evaluate, select_top
from agentda.selector.runs import read_predictions
from agentda.selector.threshold import pick_threshold

BUDGETS = [0.2, 0.353]
FRACTIONS = [0.45, 0.578, 0.717]
NEIGHBOURS = [(0, 1), (0, 2), (1, 1)]


def read_scores(run_dir: Path, split: str, examples: list[MeetingExample]) -> dict[str, list[float]]:
    """Scores per meeting, in transcript order."""
    out: dict[str, list[float]] = {}
    for ex in examples:
        utt_ids, scores = read_predictions(run_dir / "predictions" / split / f"{ex.meeting_id}.jsonl")
        if utt_ids != ex.utt_ids:
            raise ValueError(f"{run_dir}: utterance order of {ex.meeting_id} differs from the transcript")
        out[ex.meeting_id] = scores
    return out


def flat(examples: list[MeetingExample], scores: dict[str, list[float]]) -> tuple[list[float], list[int]]:
    """All scores and labels of the split, meeting after meeting."""
    all_scores: list[float] = []
    all_labels: list[int] = []
    for ex in examples:
        all_scores.extend(scores[ex.meeting_id])
        all_labels.extend(ex.labels)
    return all_scores, all_labels


def budget_recall(examples: list[MeetingExample], scores: dict[str, list[float]], fraction: float) -> float:
    """Recall when the top ``fraction`` of every meeting is kept."""
    hits = 0
    positives = 0
    for ex in examples:
        for chosen, label in zip(select_top(scores[ex.meeting_id], fraction), ex.labels, strict=True):
            hits += chosen * label
            positives += label
    return hits / positives


def selection_stats(examples: list[MeetingExample], kept: dict[str, list[bool]]) -> dict[str, float]:
    """Share kept, act recall, items touched and items fully kept for a selection."""
    n = 0
    n_kept = 0
    tp = 0
    positives = 0
    items = 0
    touched = 0
    full = 0
    for ex in examples:
        kept_ids: set[str] = set()
        for utt_id, flag, label in zip(ex.utt_ids, kept[ex.meeting_id], ex.labels, strict=True):
            n += 1
            positives += label
            if flag:
                n_kept += 1
                tp += label
                kept_ids.add(utt_id)
        t, f = item_coverage(ex.groups, kept_ids)
        items += len(ex.groups)
        touched += t
        full += f
    return {"selected": n_kept / n, "recall": tp / positives, "touched": touched / items, "full": full / items}


def at_threshold(examples: list[MeetingExample], scores: dict[str, list[float]], tau: float) -> dict[str, list[bool]]:
    """Kept flags for ``score >= tau``."""
    kept: dict[str, list[bool]] = {}
    for ex in examples:
        flags: list[bool] = []
        for score in scores[ex.meeting_id]:
            flags.append(score >= tau)
        kept[ex.meeting_id] = flags
    return kept


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def joined(values: list[float], fmt: str) -> str:
    """``values`` formatted with ``fmt`` and joined by `` | ``."""
    parts: list[str] = []
    for value in values:
        parts.append(format(value, fmt))
    return " | ".join(parts)


def extractive_ids(root: Path, meeting_id: str) -> set[str]:
    """Dialogue-act IDs in AMI's extractive summary of the meeting."""
    ids: set[str] = set()
    for act in json.loads((root / meeting_id / "extractive.json").read_text(encoding="utf-8")):
        ids.add(act["id"])
    return ids


def split_sentence_labels(examples: list[MeetingExample]) -> tuple[int, int, int, int, int]:
    """``(chains of 2+ acts, with evidence, all pieces linked, pieces in mixed chains, linked pieces in those)``."""
    chains = 0
    with_evidence = 0
    all_linked = 0
    mixed_pieces = 0
    mixed_linked = 0
    for ex in examples:
        for start, end in sentence_chains(ex.texts, ex.speakers):
            if end - start < 2:
                continue
            chains += 1
            linked = 0
            for i in range(start, end):
                linked += ex.labels[i]
            if linked == 0:
                continue
            with_evidence += 1
            if linked == end - start:
                all_linked += 1
            else:
                mixed_pieces += end - start
                mixed_linked += linked
    return chains, with_evidence, all_linked, mixed_pieces, mixed_linked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, action="append", required=True, help="run folder (repeat per seed)")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--label-split", default="train", help="second split for the split-sentence label count")
    parser.add_argument("--split-file", default="splits/ami.json")
    parser.add_argument("--root", type=Path, default=Path("data/AMI"))
    parser.add_argument("--target-recall", type=float, default=0.9)
    parser.add_argument("--extra-recall", type=float, default=0.95, help="second threshold shown in the reviews")
    parser.add_argument("--review", action="append", default=[], help="meeting to review item by item (repeat)")
    args = parser.parse_args()

    examples = load_examples(args.root, load_split(args.split_file, args.split), 8, True)
    all_scores_by_run: list[dict[str, list[float]]] = []
    taus: list[float] = []
    extra_taus: list[float] = []
    for run_dir in args.run:
        scores = read_scores(run_dir, args.split, examples)
        all_scores, all_labels = flat(examples, scores)
        all_scores_by_run.append(scores)
        taus.append(pick_threshold(all_scores, all_labels, args.target_recall))
        extra_taus.append(pick_threshold(all_scores, all_labels, args.extra_recall))
    n_acts = 0
    n_pos = 0
    for ex in examples:
        n_acts += len(ex.labels)
        n_pos += sum(ex.labels)
    print(f"{args.split}: {len(examples)} meetings, {n_acts} dialogue acts, {n_pos} evidence; {len(args.run)} runs")
    for run_dir, tau, extra in zip(args.run, taus, extra_taus, strict=True):
        print(f"  {run_dir.name}: τ(recall {args.target_recall}) {tau:.4f}, τ(recall {args.extra_recall}) {extra:.4f}")

    # ---- 1. length -------------------------------------------------------------------------------
    print("\n== 1. evidence and recall at τ by length (words after marker stripping)")
    total = {}
    pos = {}
    for b in LENGTH_BINS:
        total[b] = 0
        pos[b] = 0
    for ex in examples:
        for text, label in zip(ex.texts, ex.labels, strict=True):
            b = length_bin(len(text.split()))
            total[b] += 1
            pos[b] += label
    for b in LENGTH_BINS:
        recalls: list[float] = []
        for scores, tau in zip(all_scores_by_run, taus, strict=True):
            hit = 0
            for ex in examples:
                for text, label, score in zip(ex.texts, ex.labels, scores[ex.meeting_id], strict=True):
                    if label and score >= tau and length_bin(len(text.split())) == b:
                        hit += 1
            if pos[b]:
                recalls.append(hit / pos[b])
        recall_text = f"{mean(recalls):.3f}" if recalls else "-"
        print(f"  {b:>5} words: {total[b]:6d} acts, {pos[b]:4d} evidence ({pos[b] / n_pos:.1%} of evidence) | "
              f"recall at τ {recall_text}")

    # ---- 2. baselines ----------------------------------------------------------------------------
    print("\n== 2. baselines: AP | recall at " + joined(BUDGETS, ".1%") + " of each meeting")
    rng = random.Random(0)
    baselines: dict[str, dict[str, list[float]]] = {"random": {}, "position (late = high)": {}, "length (words)": {}}
    for ex in examples:
        rand: list[float] = []
        position: list[float] = []
        length: list[float] = []
        for i, text in enumerate(ex.texts):
            rand.append(rng.random())
            position.append(i / len(ex.texts))
            length.append(len(text.split()) + rng.random() * 1e-3)  # tiny noise breaks ties at random
        baselines["random"][ex.meeting_id] = rand
        baselines["position (late = high)"][ex.meeting_id] = position
        baselines["length (words)"][ex.meeting_id] = length
    for name, scores in baselines.items():
        s, y = flat(examples, scores)
        recalls_at = []
        for b in BUDGETS:
            recalls_at.append(budget_recall(examples, scores, b))
        recall_text = joined(recalls_at, ".3f")
        print(f"  {name:24s} AP {average_precision(s, y):.3f} | {recall_text}")
    aps: list[float] = []
    budget_recalls: dict[float, list[float]] = {}
    for b in BUDGETS:
        budget_recalls[b] = []
    for scores in all_scores_by_run:
        s, y = flat(examples, scores)
        aps.append(average_precision(s, y))
        for b in BUDGETS:
            budget_recalls[b].append(budget_recall(examples, scores, b))
    means_at = []
    for b in BUDGETS:
        means_at.append(mean(budget_recalls[b]))
    recall_text = joined(means_at, ".3f")
    print(f"  {'model (mean of runs)':24s} AP {mean(aps):.3f} | {recall_text}")

    # ---- 3. AP inside length bins ------------------------------------------------------------------
    print("\n== 3. model AP inside each length bin (evidence rate of the bin = AP of random scores)")
    for b in LENGTH_BINS:
        values: list[float] = []
        for scores in all_scores_by_run:
            s: list[float] = []
            y: list[int] = []
            for ex in examples:
                for text, label, score in zip(ex.texts, ex.labels, scores[ex.meeting_id], strict=True):
                    if length_bin(len(text.split())) == b:
                        s.append(score)
                        y.append(label)
            values.append(average_precision(s, y))
        print(f"  {b:>5} words: AP {mean(values):.3f} (evidence rate {pos[b] / total[b]:.3f})")

    # ---- 4. extractive summary -----------------------------------------------------------------------
    print("\n== 4. acts that are not gold evidence, and how many of them are in AMI's extractive summary")
    summary: dict[str, set[str]] = {}
    for ex in examples:
        summary[ex.meeting_id] = extractive_ids(args.root, ex.meeting_id)
    gold_in = 0
    for ex in examples:
        for utt_id, label in zip(ex.utt_ids, ex.labels, strict=True):
            if label and utt_id in summary[ex.meeting_id]:
                gold_in += 1
    print(f"  gold evidence in the extractive summary: {gold_in} / {n_pos}")
    for run_dir, scores, tau in zip(args.run, all_scores_by_run, taus, strict=True):
        kept_n = kept_in = dropped_n = dropped_in = 0
        unlinked: list[tuple[float, bool]] = []
        for ex in examples:
            for utt_id, label, score in zip(ex.utt_ids, ex.labels, scores[ex.meeting_id], strict=True):
                if label:
                    continue
                in_summary = utt_id in summary[ex.meeting_id]
                unlinked.append((score, in_summary))
                if score >= tau:
                    kept_n += 1
                    kept_in += in_summary
                else:
                    dropped_n += 1
                    dropped_in += in_summary
        unlinked.sort(reverse=True)
        top_in = 0
        for _, in_summary in unlinked[:300]:
            top_in += in_summary
        print(f"  {run_dir.name}: kept, not linked {kept_in}/{kept_n} ({kept_in / kept_n:.1%}) in summary | "
              f"dropped, not linked {dropped_in}/{dropped_n} ({dropped_in / dropped_n:.1%}) | "
              f"top 300 unlinked {top_in}/300")

    # ---- 5. labels inside split sentences ---------------------------------------------------------------
    print("\n== 5. split sentences (acts of one speaker; the earlier act has no . ? !), labels only")
    label_examples = load_examples(args.root, load_split(args.split_file, args.label_split), 8, True)
    for name, exs in [(args.split, examples), (args.label_split, label_examples)]:
        chains, with_ev, all_linked, mixed, mixed_linked = split_sentence_labels(exs)
        print(f"  {name}: {chains} split sentences; {with_ev} contain evidence: all pieces linked {all_linked}, "
              f"only some {with_ev - all_linked} ({mixed_linked} of {mixed} pieces linked in those)")

    # ---- 6. shared score inside split sentences ----------------------------------------------------------
    print("\n== 6. every piece of a split sentence gets the sentence's highest score (τ re-picked for the target)")
    for mode in ["as predicted", "chain max"]:
        aps = []
        sels = []
        dist1 = []
        for scores in all_scores_by_run:
            variant: dict[str, list[float]] = {}
            for ex in examples:
                if mode == "chain max":
                    variant[ex.meeting_id] = chain_max(scores[ex.meeting_id], sentence_chains(ex.texts, ex.speakers))
                else:
                    variant[ex.meeting_id] = scores[ex.meeting_id]
            s, y = flat(examples, variant)
            tau = pick_threshold(s, y, args.target_recall)
            meetings: list[MeetingScores] = []
            for ex in examples:
                meetings.append(MeetingScores(ex.meeting_id, ex.utt_ids, ex.labels, variant[ex.meeting_id], ex.groups))
            m = evaluate(meetings, tau, [0.2])
            aps.append(m["average_precision"])
            sels.append(m["selected_fraction"])
            dist1.append(m["recall_by_distance"]["1"]["recall"])
        print(f"  {mode:12s}: AP {mean(aps):.3f} | selected at τ {mean(sels):.1%} | recall at distance 1 {mean(dist1):.3f}")

    # ---- 7. item coverage per meeting --------------------------------------------------------------------
    print(f"\n== 7. gold items per meeting at τ (first run: {args.run[0].name}); touched = at least one evidence act kept")
    scores, tau = all_scores_by_run[0], taus[0]
    items_total = items_touched = 0
    for ex in examples:
        kept_ids: set[str] = set()
        for utt_id, score in zip(ex.utt_ids, scores[ex.meeting_id], strict=True):
            if score >= tau:
                kept_ids.add(utt_id)
        touched, full = item_coverage(ex.groups, kept_ids)
        items_total += len(ex.groups)
        items_touched += touched
        kept_share = len(kept_ids) / len(ex.utt_ids)
        print(f"  {ex.meeting_id}: {len(ex.utt_ids):5d} acts, kept {kept_share:5.1%}, items touched {touched}/{len(ex.groups)}, "
              f"fully kept {full}/{len(ex.groups)}")
    print(f"  all: items touched {items_touched}/{items_total}")

    # ---- 8. lower threshold against neighbours -------------------------------------------------------------
    print("\n== 8. what S2 would receive (mean of runs): share kept | act recall | items touched | items fully kept")
    rows: list[tuple[str, list[dict[str, float]]]] = []
    base_stats: list[dict[str, float]] = []
    for scores, tau in zip(all_scores_by_run, taus, strict=True):
        base_stats.append(selection_stats(examples, at_threshold(examples, scores, tau)))
    rows.append((f"τ for recall {args.target_recall}", base_stats))
    for before, after in NEIGHBOURS:
        stats_list: list[dict[str, float]] = []
        for scores, tau in zip(all_scores_by_run, taus, strict=True):
            kept = at_threshold(examples, scores, tau)
            grown: dict[str, list[bool]] = {}
            for meeting_id, flags in kept.items():
                grown[meeting_id] = expand(flags, before, after)
            stats_list.append(selection_stats(examples, grown))
        rows.append((f"τ + {before} act(s) before, {after} after", stats_list))
    for fraction in FRACTIONS:
        stats_list = []
        for scores in all_scores_by_run:
            s, _ = flat(examples, scores)
            stats_list.append(selection_stats(examples, at_threshold(examples, scores, threshold_for_fraction(s, fraction))))
        rows.append((f"lower τ, keep {fraction:.1%}", stats_list))
    for name, stats_list in rows:
        values = []
        for key in ["selected", "recall", "touched", "full"]:
            column: list[float] = []
            for st in stats_list:
                column.append(st[key])
            values.append(mean(column))
        print(f"  {name:32s} {values[0]:6.1%} | {values[1]:.3f} | {values[2]:.3f} | {values[3]:.3f}")

    # ---- 9. reviews ---------------------------------------------------------------------------------------
    for meeting_id in args.review:
        ex = None
        for candidate in examples:
            if candidate.meeting_id == meeting_id:
                ex = candidate
        if ex is None:
            raise ValueError(f"{meeting_id} is not in split {args.split}")
        print(f"\n== 9. {meeting_id}: per run, ✓ kept at recall {args.target_recall}, "
              f"½ kept only at {args.extra_recall}, ✗ dropped at both")
        index: dict[str, int] = {}
        for i, utt_id in enumerate(ex.utt_ids):
            index[utt_id] = i
        for run_dir, scores, tau, extra in zip(args.run, all_scores_by_run, taus, extra_taus, strict=True):
            for name, t in [(args.target_recall, tau), (args.extra_recall, extra)]:
                kept_ids = set()
                for utt_id, score in zip(ex.utt_ids, scores[meeting_id], strict=True):
                    if score >= t:
                        kept_ids.add(utt_id)
                tp = 0
                for utt_id, label in zip(ex.utt_ids, ex.labels, strict=True):
                    if label and utt_id in kept_ids:
                        tp += 1
                touched, full = item_coverage(ex.groups, kept_ids)
                print(f"  {run_dir.name} recall {name}: kept {len(kept_ids)}/{len(ex.utt_ids)} "
                      f"({len(kept_ids) / len(ex.utt_ids):.1%}) | evidence {tp}/{sum(ex.labels)} | "
                      f"items touched {touched}/{len(ex.groups)}, fully kept {full}/{len(ex.groups)}")
        ann = load_ann(args.root / meeting_id)
        for item_type in ITEM_TYPES:
            for item in getattr(ann, item_type):
                if not item.evidence:
                    continue
                print(f"  [{item_type}] {item.desc}")
                members: list[str] = []
                for utt_id in item.evidence:
                    if utt_id not in members:
                        members.append(utt_id)
                for utt_id in members:
                    i = index[utt_id]
                    marks: list[str] = []
                    for scores, tau, extra in zip(all_scores_by_run, taus, extra_taus, strict=True):
                        score = scores[meeting_id][i]
                        mark = "✗"
                        if score >= tau:
                            mark = "✓"
                        elif score >= extra:
                            mark = "½"
                        marks.append(f"{mark}{score:.2f}")
                    print(f"     #{i:<5d} {' '.join(marks)}  {ex.texts[i][:110]}")


if __name__ == "__main__":
    main()
