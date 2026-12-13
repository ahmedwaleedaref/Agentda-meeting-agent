"""Compare predicted MeetingAnns with gold MeetingAnns.

Items are matched only within the same type (gold decisions vs predicted decisions, etc.).
Metrics are micro-averaged: counts are summed over all meetings, then P/R/F1 computed once.
P, R and F1 are defined as 0 when their denominator is 0.
No ROUGE or other n-gram metrics.
"""

from typing import Any

from agentda.eval.judge import JudgeConfig, is_match
from agentda.schema import MeetingAnn
from agentda.schema.meeting_ann import Item


def prf(tp: int, n_gold: int, n_pred: int) -> tuple[float, float, float]:
    """P = tp/n_pred, R = tp/n_gold, F1 = 2PR/(P+R); each is 0 when its denominator is 0."""
    raise NotImplementedError


def evidence_f1(gold_ids: list[str], pred_ids: list[str]) -> tuple[float, float, float]:
    """Set-based evidence precision, recall and F1 between two lists of utterance IDs."""
    raise NotImplementedError


# NOTE (matching): greedy, order-dependent.
# Gold items are visited in file order; each takes the first unused pred the judge accepts.
# Known issue: an early gold item can take the only valid partner of a later one,
# which undercounts TP (e.g. G1→P1 blocks G2, whose only match is P1; optimal is G1–P2, G2–P1).
# Planned fix: build the gold × pred judge matrix M (0/1) and use maximum bipartite matching
#   rows, cols = scipy.optimize.linear_sum_assignment(M, maximize=True); keep pairs with M > 0.
# Tie-break for evidence F1: W = M + eps * S, S in [0,1] (graded judge similarity), eps < 1/min(n_gold, n_pred).
def match_greedy(
    gold_items: list[Item], pred_items: list[Item], item_type: str, judge_cfg: JudgeConfig
) -> list[tuple[int, int]]:
    """Greedily match gold to predicted items of one type, asking the LLM judge (``is_match``).

    Returns the final ``(gold_idx, pred_idx)`` pairs. Judge answers are not recorded.
    Deterministic given cached judge answers.
    """
    raise NotImplementedError


def match_meeting(gold: MeetingAnn, pred: MeetingAnn, judge_cfg: JudgeConfig) -> dict[str, Any]:
    """Match one meeting, type by type.

    Returns, per item type: final pairs and evidence P/R/F1 for each pair.
    This is what ``scripts/score.py`` writes to ``matches/<meeting_id>.json``.
    """
    raise NotImplementedError


def evaluate(
    gold_anns: dict[str, MeetingAnn],
    pred_anns: dict[str, MeetingAnn],
    judge_cfg: JudgeConfig,
    pred_infos: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Score all meetings (keyed by meeting ID). A gold meeting with no prediction counts as empty.

    Returns ``(metrics, matches)``:
    - ``metrics``: per type and overall TP, n_gold, n_pred, P, R, F1 (micro-averaged);
      evidence scores over matched pairs, excluding pairs whose gold evidence is empty
      (with the number excluded), reported two ways:
        ``evidence_macro``: mean of the per-pair P/R/F1 (each item counts equally);
        ``evidence_micro``: sum TP_ev, n_gold_ev, n_pred_ev over pairs, then P/R/F1 once
        (each evidence ID counts equally);
      total hallucinated evidence IDs from ``pred_infos``.
    - ``matches``: ``match_meeting`` output per meeting ID.

    ``metrics`` shape (written to metrics.json and read by ``runs.results_row``)::

        {
          "action_items": {"tp", "n_gold", "n_pred", "p", "r", "f1"},
          "decisions":    {... same keys ...},
          "problems":     {... same keys ...},
          "overall":      {... same keys, counts summed over the three types ...},
          "evidence_micro": {"tp", "n_gold", "n_pred", "p", "r", "f1"},   # summed over pairs
          "evidence_macro": {"n_pairs", "p", "r", "f1"},                  # mean over pairs
          "n_evidence_pairs_excluded": int,   # matched pairs whose gold evidence is empty
          "n_invalid_ids": int,               # hallucinated evidence IDs, from pred_infos
        }
    """
    raise NotImplementedError
