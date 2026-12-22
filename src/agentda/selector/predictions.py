"""Selector prediction files: one JSON object per utterance, {"seg_id", "label", "scores"}.

seg_id = Utterance.id ; scores = {"no": p, "yes": p} (from model.predict) ; label = the argmax.
Ported from smi/eval/prediction_schema.py and smi/jsonl.py (C1/encoder-baseline @ 1fefa4d). Changes from smi:
the label set is labels.LABELS ; iter_jsonl and its duplicate-key check moved in here (one user).
"""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from agentda.selector.labels import LABELS

REQUIRED_KEYS = {"seg_id", "label", "scores"}
SCORE_SUM_TOLERANCE = 1e-3


class PredictionFileError(ValueError):
    """Raised when a prediction file breaks the selector prediction schema."""


class _DuplicateKeyError(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """json.loads keeps the last value of a repeated key without a word ; refuse it instead."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen:
                raise _DuplicateKeyError(key)
            seen.add(key)
    return obj


def iter_jsonl(
    lines: Iterable[str], where: str = "", error: type[ValueError] = ValueError
) -> Iterator[tuple[int, object]]:
    """
    yield (line_no, parsed value) for every non-blank line ; line numbers count blank lines too.
    where : prefix of every error message (e.g. a file name)
    error : exception class raised on invalid JSON or a key repeated inside one object
    """
    for line_no, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line, object_pairs_hook=_reject_duplicate_keys)
        except _DuplicateKeyError as e:
            raise error(f"{where}line {line_no}: duplicate key {e.args[0]!r}") from None
        except json.JSONDecodeError as e:
            raise error(f"{where}line {line_no}: invalid JSON ({e.msg})") from e
        yield line_no, value


def validate_one_parsed_json(record: object, line_no: int | None = None) -> None:
    """
    checks one record :
    1. only 3 keys exist with name seg_id , label , scores
    2. types : seg_id str , label str , scores dict[str, float] or None ; seg_id and label cannot be empty
    3. the label belongs to labels.LABELS
    4. if scores is not None : exactly the LABELS keys , each value a number in [0, 1] , sum is 1 within tolerance
    no need to check id duplication here
    raises PredictionFileError on the first problem found
    """
    where = ""
    if line_no is not None:
        where = f"line {line_no}: "

    # 1. exactly the 3 keys
    if not isinstance(record, dict):
        raise PredictionFileError(f"{where}expected a JSON object, got {type(record).__name__}")
    keys = set(record)
    if keys != REQUIRED_KEYS:
        missing = sorted(REQUIRED_KEYS - keys)
        extra = sorted(keys - REQUIRED_KEYS)
        raise PredictionFileError(f"{where}wrong keys, missing={missing} extra={extra}")

    # 2. types
    seg_id = record["seg_id"]
    label = record["label"]
    scores = record["scores"]
    if not isinstance(seg_id, str) or not seg_id:
        raise PredictionFileError(f"{where}seg_id must be a non-empty string, got {seg_id!r}")
    if not isinstance(label, str) or not label:
        raise PredictionFileError(f"{where}label must be a non-empty string, got {label!r}")
    if scores is not None and not isinstance(scores, dict):
        raise PredictionFileError(f"{where}scores must be an object or null, got {type(scores).__name__}")

    # 3. label in the label set
    if label not in LABELS:
        raise PredictionFileError(f"{where}label {label!r} not in {LABELS}")

    # 4. scores
    if scores is None:
        return
    if set(scores) != set(LABELS):
        missing = sorted(set(LABELS) - set(scores))
        extra = sorted(set(scores) - set(LABELS))
        raise PredictionFileError(f"{where}scores has wrong keys, missing={missing} extra={extra}")
    for name, value in scores.items():
        # bool is a subclass of int, so reject it explicitly; NaN fails the range check
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise PredictionFileError(f"{where}score for {name!r} must be a number in [0, 1], got {value!r}")
    total = sum(scores.values())
    if abs(total - 1.0) > SCORE_SUM_TOLERANCE:
        raise PredictionFileError(f"{where}scores sum to {total}, expected 1 ± {SCORE_SUM_TOLERANCE}")


def load_predictions(path: str | Path) -> dict[str, dict]:
    """
    read a prediction file written by write_predictions : {seg_id: {"label": ..., "scores": ...}}.
    blank lines skipped ; invalid JSON , repeated keys , a broken record , a duplicate seg_id ,
    or a mixed file (some records with scores , some null) raise PredictionFileError.
    """
    records: dict[str, dict] = {}
    has_scores = None  # set by the first record; a file is all-scores or all-null

    with open(path, "r", encoding="utf-8") as prediction_file:
        for line_no, parsed_record in iter_jsonl(prediction_file, error=PredictionFileError):
            validate_one_parsed_json(parsed_record, line_no)
            seg_id = parsed_record["seg_id"]
            if seg_id in records:
                raise PredictionFileError(f"line {line_no}: duplicate seg_id {seg_id!r}")
            record_has_scores = parsed_record["scores"] is not None
            if has_scores is None:
                has_scores = record_has_scores
            elif record_has_scores != has_scores:
                raise PredictionFileError(f"line {line_no}: mixed file, some records have scores and some are null")
            records[seg_id] = {"label": parsed_record["label"], "scores": parsed_record["scores"]}

    return records


def write_predictions(records: dict[str, dict], path: str | Path) -> None:
    """
    the inverse of load_predictions : write records ({seg_id: {"label": ..., "scores": ...}} , e.g. from predict)
    one JSON object per line : {"seg_id": ..., "label": ..., "scores": ...}

    every record is checked with validate_one_parsed_json before anything is written ,
    so a broken file is never created (same rules as load_predictions , incl. all-scores or all-null).
    lines are sorted by seg_id , so the same predictions always give the same file.
    raises PredictionFileError on an invalid record or a mixed file ;
    raises FileExistsError if path already exists : a run's files are never overwritten
    """
    lines: list[str] = []
    has_scores = None
    for seg_id in sorted(records):
        record = {"seg_id": seg_id, "label": records[seg_id]["label"], "scores": records[seg_id]["scores"]}
        validate_one_parsed_json(record)
        record_has_scores = record["scores"] is not None
        if has_scores is None:
            has_scores = record_has_scores
        elif record_has_scores != has_scores:
            raise PredictionFileError(f"seg_id {seg_id!r}: mixed records, some have scores and some are null")
        lines.append(json.dumps(record))

    # "x" = create a new file , fail if it already exists
    with open(path, "x", encoding="utf-8") as prediction_file:
        for line in lines:
            prediction_file.write(line + "\n")
