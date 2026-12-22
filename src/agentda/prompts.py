"""Build prompts from versioned files.

A prompt is a template file with ``{placeholders}``, filled with text or with other prompt files.
"""

import re
from pathlib import Path

_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


def read_prompt(path: str | Path) -> str:
    """The text of a prompt file, without surrounding blank lines."""
    return Path(path).read_text(encoding="utf-8").strip()


def join_prompts(paths: list[str]) -> str:
    """The texts of several prompt files, separated by blank lines."""
    texts: list[str] = []
    for path in paths:
        texts.append(read_prompt(path))
    return "\n\n".join(texts)


def fill_template(template: str, values: dict[str, str]) -> str:
    """Replace every ``{name}`` with ``values[name]``.

    JSON braces are left alone, and inserted text is not searched for placeholders again. Raises
    ``ValueError`` if the template and ``values`` do not name the same placeholders, so a part cannot
    silently go missing from a prompt.
    """
    names = set(_PLACEHOLDER.findall(template))
    if names != set(values):
        raise ValueError(f"template has placeholders {sorted(names)}, but the values are {sorted(values)}")

    def value_of(match: re.Match[str]) -> str:
        return values[match.group(1)]

    return _PLACEHOLDER.sub(value_of, template)
