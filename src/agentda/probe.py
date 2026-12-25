"""Position tests (task F). Test 1, copy by ID: show a window of transcript, ask for the exact text of one line.

``counts`` always holds the number of tokens of each transcript line, in order.
"""

import random
import re
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from tokenizers import Tokenizer

from agentda.llm.client import LLMConfig
from agentda.pipelines.common import render_transcript
from agentda.runs import DatasetConfig, load_yaml
from agentda.schema import Meeting

LINE_PREFIX = re.compile(r"^u\d+ \[[^\]]*\]: ")  # "u47 [C]: "
MIN_SIMILARITY = 0.6  # below this word overlap (0..1) with every line, an answer is "invented"


class ProbeSettings(BaseModel):
    """What to ask."""

    prompt: str
    tokenizer: str  # Hugging Face repo with the model's tokenizer.json
    tokenizer_revision: str
    window_tokens: list[int]
    positions: list[float]  # 0.0 = start of the window, 1.0 = end
    position_tolerance: float
    lines_per_position: int  # one LLM call per line
    min_words: int  # shorter lines are not used as targets
    min_meeting_tokens: int  # shorter meetings are skipped
    seed: int
    pass_overall: float  # a size passes if its exact-copy rate reaches this ...
    pass_position: float  # ... and the rate at every position reaches this


class ProbeConfig(BaseModel):
    """One probe run: a complete YAML file."""

    name: str
    dataset: DatasetConfig
    probe: ProbeSettings
    llm: LLMConfig


def load_probe_config(path: str | Path) -> ProbeConfig:
    """Load and validate a probe config YAML."""
    return ProbeConfig.model_validate(load_yaml(path))


def load_token_counter(settings: ProbeSettings) -> Callable[[str], int]:
    """A function that counts tokens with the model's own tokenizer (until task A's counter lands)."""
    # token=False: the repo is public, and an expired login saved on the machine would make the download fail
    tokenizer = Tokenizer.from_pretrained(
        settings.tokenizer, revision=settings.tokenizer_revision, token=False
    ).compile()

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=None).ids)

    return count


# --- questions ------------------------------------------------------------------------------------


def choose_window(counts: list[int], size: int, rng: random.Random) -> tuple[int, int] | None:
    """Lines ``first`` to ``end`` (not included): whole lines, at most ``size`` tokens, at a random place.

    ``None`` if the meeting has fewer than ``size`` tokens.
    """
    starts: list[int] = []
    for start in range(len(counts)):
        if sum(counts[start:]) >= size:
            starts.append(start)
    if not starts:
        return None

    first = rng.choice(starts)
    end = first
    while end < len(counts) and sum(counts[first : end + 1]) <= size:
        end += 1
    return first, end


def line_position(counts: list[int], first: int, end: int, index: int) -> float:
    """Where the middle of line ``index`` sits in the window ``first``..``end``, measured in tokens (0..1)."""
    return (sum(counts[first:index]) + counts[index] / 2) / sum(counts[first:end])


def words(text: str) -> list[str]:
    """Lower-case words, without punctuation."""
    return re.findall(r"[\w']+", text.lower())


def usable_lines(texts: list[str], first: int, end: int, min_words: int) -> list[int]:
    """Lines that can be a target: long enough, no ``<marker>``, and not said twice in the window.

    With a repeated line such as "Yeah ." the model could read the wrong one and still look correct.
    """
    window_words: list[list[str]] = []
    for text in texts[first:end]:
        window_words.append(words(text))

    usable: list[int] = []
    for index in range(first, end):
        line_words = words(texts[index])
        if len(line_words) >= min_words and "<" not in texts[index] and window_words.count(line_words) == 1:
            usable.append(index)
    return usable


def build_questions(
    meeting: Meeting, settings: ProbeSettings, template: str, count_tokens: Callable[[str], int]
) -> list[dict[str, Any]]:
    """All questions for one meeting; window sizes that do not fit the meeting are skipped."""
    # The full meeting is rendered before cutting, so lines keep the IDs of the full meeting.
    transcript, id_map = render_transcript(meeting)
    lines = transcript.split("\n")
    short_ids = list(id_map)
    texts: list[str] = []
    for utterance in meeting.utterances:
        texts.append(utterance.text)
    if len(lines) != len(texts):
        raise ValueError(f"{meeting.id}: an utterance contains a line break")

    counts: list[int] = []
    for line in lines:
        counts.append(count_tokens(line + "\n"))
    if sum(counts) < settings.min_meeting_tokens:
        return []

    questions: list[dict[str, Any]] = []
    for size in settings.window_tokens:
        rng = random.Random(f"{settings.seed}/{meeting.id}/{size}")  # same choices in every run
        window = choose_window(counts, size, rng)
        if window is None:
            continue
        first, end = window
        usable = usable_lines(texts, first, end, settings.min_words)

        for position in settings.positions:
            targets: list[int] = []
            for index in usable:
                if abs(line_position(counts, first, end, index) - position) <= settings.position_tolerance:
                    targets.append(index)
            if len(targets) > settings.lines_per_position:
                targets = sorted(rng.sample(targets, settings.lines_per_position))

            for index in targets:
                # {id} first, so that the transcript stays exactly as it is
                prompt = template.replace("{id}", short_ids[index])
                prompt = prompt.replace("{transcript}", "\n".join(lines[first:end]))
                question = {
                    "meeting_id": meeting.id,
                    "window_tokens": size,
                    "n_window_tokens": sum(counts[first:end]),
                    "position": position,
                    "actual_position": round(line_position(counts, first, end, index), 4),
                    "short_id": short_ids[index],
                    "utterance_id": id_map[short_ids[index]],
                    "target": texts[index],
                    "texts": dict(zip(short_ids[first:end], texts[first:end], strict=True)),
                    "prompt": prompt,
                }
                questions.append(question)
    return questions


# --- scoring --------------------------------------------------------------------------------------


def label_answer(answer: str, short_id: str, texts: dict[str, str]) -> dict[str, Any]:
    """Compare an answer with line ``short_id``; ``texts`` holds every line of the window.

    Only an exact copy is ``correct`` (a leading "u47 [C]: " is allowed). Any other answer is traced to the most
    similar line, the nearest one if several fit: the target (``changed_text``), another line (``wrong_line``,
    with its ``distance`` in lines) or none (``invented``).
    """
    answer = LINE_PREFIX.sub("", answer.strip()).strip()
    if answer == "":
        return {"label": "no_answer", "copied_id": None, "distance": None}
    if answer == texts[short_id].strip():
        return {"label": "correct", "copied_id": short_id, "distance": 0}

    short_ids = list(texts)
    target_index = short_ids.index(short_id)
    best = (0.0, 0)  # (similarity, -distance in lines): more similar wins, then nearer
    best_id = short_id
    for index, other_id in enumerate(short_ids):
        similarity = SequenceMatcher(None, words(answer), words(texts[other_id]), autojunk=False).ratio()
        if answer == texts[other_id].strip():
            similarity = 2.0  # an exact copy beats every similar line
        if (similarity, -abs(index - target_index)) > best:
            best = (similarity, -abs(index - target_index))
            best_id = other_id

    if best[0] < MIN_SIMILARITY:
        return {"label": "invented", "copied_id": None, "distance": None}
    if best_id == short_id:
        return {"label": "changed_text", "copied_id": short_id, "distance": 0}
    distance = short_ids.index(best_id) - target_index
    return {"label": "wrong_line", "copied_id": best_id, "distance": distance}


def summarise(records: list[dict[str, Any]], pass_overall: float, pass_position: float) -> list[dict[str, Any]]:
    """Per window size: exact-copy rate overall and by position, best-worst gap, label counts, pass or fail."""
    labels_by_size: dict[int, dict[float, list[str]]] = {}
    for record in records:
        by_position = labels_by_size.setdefault(record["window_tokens"], {})
        by_position.setdefault(record["position"], []).append(record["label"])

    summaries: list[dict[str, Any]] = []
    for size in sorted(labels_by_size):
        all_labels: list[str] = []
        rates: list[float] = []
        rows: list[dict[str, Any]] = []
        for position in sorted(labels_by_size[size]):
            labels = labels_by_size[size][position]
            rate = labels.count("correct") / len(labels)
            all_labels.extend(labels)
            rates.append(rate)
            rows.append({"position": position, "n": len(labels), "exact": rate})

        label_counts: dict[str, int] = {}
        for label in all_labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        overall = all_labels.count("correct") / len(all_labels)
        summary = {
            "window_tokens": size,
            "n": len(all_labels),
            "exact": overall,
            "by_position": rows,
            "gap": max(rates) - min(rates),
            "labels": label_counts,
            "passed": overall >= pass_overall and min(rates) >= pass_position,
        }
        summaries.append(summary)
    return summaries
