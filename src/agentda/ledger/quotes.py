"""Check that a quote the model gives as proof is really in the transcript."""

import re

# Hesitations the model tends to leave out of its quotes.
FILLERS = {"uh", "um", "mm", "hmm", "er", "erm"}

# A quote may lie this many utterances before or after a cited one, and may run over this many utterances.
QUOTE_DISTANCE = 5
QUOTE_SPAN = 3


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


def find_quote_nearby(quote: str, evidence: list[str], texts: dict[str, str]) -> list[str]:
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

                if quote_matches(quote, window_texts):
                    return window

    return []
