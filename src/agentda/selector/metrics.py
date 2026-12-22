"""S1 selector metrics: utterance-level P / R / F1 against the union of gold evidence IDs.

Kept apart from eval/eval_meet_ann.py (items + LLM judge): the selector is scored on utterance IDs only.

prf_from_sets is ported from smi/eval/layer1_metrics.py (C1/encoder-baseline @ 1fefa4d), unchanged.
Everything else here is a stub.
"""


def prf_from_sets(pred_ids: set[str], gold_ids: set[str]) -> dict:
    """
    P / R / F1 / support for one class.
    pred_ids : ids the model labelled with this class
    gold_ids : ids whose gold label is this class

    returns {"p": float, "r": float, "f1": float, "support": int} ; P, R, F1 = 0 when their denominator is 0
    """
    correct = len(pred_ids & gold_ids)  # predicted as this class and gold is this class
    p = correct / len(pred_ids) if pred_ids else 0.0
    r = correct / len(gold_ids) if gold_ids else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"p": p, "r": r, "f1": f1, "support": len(gold_ids)}


def selected_ids(scores: dict[str, float], threshold: float) -> set[str]:
    """The utterance ids whose score (p(yes)) is >= threshold."""
    raise NotImplementedError


def prf_at_threshold(scores: dict[str, float], gold_ids: set[str], threshold: float) -> dict:
    """P / R / F1 of the "yes" class when every utterance with score >= threshold is selected.

    scores   : utterance id -> p(yes), for every utterance of the scored meetings
    gold_ids : union of gold evidence ids of the same meetings
    returns prf_from_sets(...) plus {"threshold", "n_selected", "n_utterances"}
    """
    raise NotImplementedError


def threshold_for_recall(scores: dict[str, float], gold_ids: set[str], target_recall: float) -> float:
    """The highest threshold whose recall is >= target_recall (chosen on dev, then fixed for test)."""
    raise NotImplementedError


def recall_by_type(selected: set[str], gold_ids_by_type: dict[str, set[str]]) -> dict[str, dict]:
    """Recall per item type (action_items, decisions, problems): AMI has no evidence roles, so types stand in."""
    raise NotImplementedError


def recall_by_position(selected: set[str], gold_ids: set[str], position: dict[str, float], n_bins: int) -> list[dict]:
    """Recall per bin of relative position in the meeting (position = utterance index / meeting length)."""
    raise NotImplementedError


def recall_by_distance(selected: set[str], gold_sets: list[list[str]], index: dict[str, int]) -> list[dict]:
    """Recall per distance, in utterances, between a gold evidence utterance and the nearest other utterance
    of the same item's evidence set. The test that decides whether design C is built."""
    raise NotImplementedError


def random_baseline(utterance_ids: list[str], gold_ids: set[str], n_selected: int, seed: int) -> dict:
    """P / R / F1 of a random selector with the same budget (n_selected utterances): the floor."""
    raise NotImplementedError
