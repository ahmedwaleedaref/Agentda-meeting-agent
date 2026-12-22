"""Selector metrics (pure Python). Same definitions as Design B, so the two designs are comparable."""


def average_precision(scores: list[float], labels: list[int]) -> float:
    """Average precision: going down the ranking (highest score first), the mean of the precision at each positive.

    Utterances with the same score form one level and are taken together: AP adds
    ``(new positives / all positives) * (precision after the level)`` per level, so ties are not ordered by luck.
    Raises ``ValueError`` if there is no positive.
    """
    n_pos = sum(labels)
    if n_pos == 0:
        raise ValueError("no positive labels: average precision is undefined")
    pairs: list[tuple[float, int]] = []
    for score, label in zip(scores, labels, strict=True):
        pairs.append((-score, label))
    pairs.sort()  # highest score first

    ap = 0.0
    true_pos = 0
    seen = 0
    i = 0
    while i < len(pairs):
        level = pairs[i][0]
        new_pos = 0
        while i < len(pairs) and pairs[i][0] == level:
            new_pos += pairs[i][1]
            seen += 1
            i += 1
        true_pos += new_pos
        ap += (new_pos / n_pos) * (true_pos / seen)
    return ap
