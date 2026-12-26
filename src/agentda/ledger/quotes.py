"""Check that a quote the model gives as proof is really in the transcript.

An exact quote has the same words without gaps. A tolerant match also accepts a real quote that the
model tidied up: it left words out and wrote ``...``, or it repaired a stutter.
"""

import re

# Hesitations the model tends to leave out of its quotes.
FILLERS = {"uh", "um", "mm", "hmm", "er", "erm"}

# A quote may lie this many utterances before or after a cited one, and may run over this many utterances.
QUOTE_DISTANCE = 5
QUOTE_SPAN = 3

# Tolerant match: at most this many words may be left out where the model wrote "...".
MAX_OMITTED_WORDS = 20

# Tolerant match: a spoken word this long may be the cut-off beginning of a quoted word ("onl" for "only").
MIN_CUT_OFF_LENGTH = 3

# Never skipped as a stutter: without them a quote can mean the opposite.
NEGATIONS = {"no", "not"}


def normalise(text: str) -> str:
    """Lower-case words separated by single spaces, without markers (``<vocalsound>``), punctuation and fillers."""
    text = text.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"['_]", "", text)  # "it's" -> "its", AMI's "d_v_d_" -> "dvd"

    words: list[str] = []
    for word in re.findall(r"\w+", text):
        if word not in FILLERS:
            words.append(word)

    return " ".join(words)


def quote_matches(quote: str, texts: list[str]) -> bool:
    """True if the quote's words appear, in order and without gaps, in the utterances read one after another."""
    quote_words = normalise(quote)
    source_words = normalise(" ".join(texts))

    if quote_words == "":
        return False

    # The spaces make sure that only whole words match: "strong" is not in "stronger".
    return f" {quote_words} " in f" {source_words} "


def is_same_word(quoted: str, spoken: str) -> bool:
    """True if the words are equal, or the spoken word is the cut-off beginning of the quoted one."""
    if quoted == spoken:
        return True
    if spoken in NEGATIONS or len(spoken) < MIN_CUT_OFF_LENGTH:
        return False
    return quoted.startswith(spoken)


def is_restart(spoken: str, quoted_words: list[str]) -> bool:
    """True if a spoken word may be a stutter: the quote has the same word, or a word that begins like it."""
    if spoken in NEGATIONS:
        return False
    for quoted in quoted_words:
        if quoted.startswith(spoken):
            return True
    return False


def match_from(quoted_words: list[str], spoken_words: list[str], start: int) -> int | None:
    """Match the quoted words one by one from ``start``, skipping stutters in between.

    Returns the position after the last matched word, or ``None`` if they do not match.
    """
    position = start

    for quoted in quoted_words:
        while position < len(spoken_words) and not is_same_word(quoted, spoken_words[position]):
            is_first_word = position == start
            if is_first_word or not is_restart(spoken_words[position], quoted_words):
                return None
            position += 1

        if position == len(spoken_words):
            return None
        position += 1

    return position


def parts_match_from(parts: list[list[str]], spoken_words: list[str], start: int) -> bool:
    """True if the first part matches at ``start`` and every other part follows close behind the one before."""
    position = match_from(parts[0], spoken_words, start)
    if position is None:
        return False

    for part in parts[1:]:
        end = None
        last_start = min(position + MAX_OMITTED_WORDS, len(spoken_words) - 1)
        for part_start in range(position, last_start + 1):
            end = match_from(part, spoken_words, part_start)
            if end is not None:
                break

        if end is None:
            return False
        position = end

    return True


def quote_matches_tolerantly(quote: str, texts: list[str]) -> bool:
    """Like ``quote_matches``, but words may be missing at ``...`` and where the speaker stuttered."""
    parts: list[list[str]] = []
    for part in re.split(r"\.\.+|…", quote):
        words = normalise(part).split()
        if words:
            parts.append(words)

    if not parts:
        return False

    spoken_words = normalise(" ".join(texts)).split()
    for start in range(len(spoken_words)):
        if parts_match_from(parts, spoken_words, start):
            return True
    return False


def find_quote_nearby(quote: str, evidence: list[str], texts: dict[str, str], tolerant: bool = False) -> list[str]:
    """IDs of the utterances near ``evidence`` that contain the quote, or an empty list.

    Models often quote the statement but cite only the "yeah" that follows it. The shortest run of
    utterances that contains the quote is returned.
    """
    short_ids = list(texts)

    for span in range(1, QUOTE_SPAN + 1):
        for cited in evidence:
            position = short_ids.index(cited)
            first_start = max(0, position - QUOTE_DISTANCE)
            last_start = position + QUOTE_DISTANCE

            for start in range(first_start, last_start + 1):
                window = short_ids[start : start + span]

                window_texts: list[str] = []
                for short_id in window:
                    window_texts.append(texts[short_id])

                if tolerant:
                    found = quote_matches_tolerantly(quote, window_texts)
                else:
                    found = quote_matches(quote, window_texts)
                if found:
                    return window

    return []
