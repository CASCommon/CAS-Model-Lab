"""Deterministic graders. The same output always gets the same grade, and the rules fit on one page.

docs/BENCHMARK_METHODOLOGY.md describes them for readers. Keep the two in step.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

# Stored with every run. Raise it when a change in this file could give a saved output another grade.
GRADER_RULES = 1


class Grade(NamedTuple):
    passed: bool
    answer: str  # the part of the output that was compared


@dataclass(frozen=True)
class Grader:
    grade: Callable[[str, Any], Grade]
    check: Callable[[Any], str | None]  # what is wrong with an expected value, or None
    describe: Callable[[Any], str]  # the expected value as shown to people


# -- text: a short answer, with accepted alternatives --------------------------------------------------


def _normalize(text: str) -> str:
    """Ignore case, accents, quotes, a leading article and punctuation at the ends."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = " ".join(text.split())
    text = re.sub(r"^(?:(?!-\d)[\W_])+|[\W_]+$", "", text)  # keeps the minus of -4
    return re.sub(r"^(?:the|a|an)\s+(?=\S)", "", text)


def _grade_text(output: str, expected: list[str]) -> Grade:
    """Pass when the first line is an accepted answer, or starts with one and then goes on.

    “Jupiter, the largest planet” passes for “Jupiter”. “60” does not pass for “6”, and “6.5” doesn't
    either.
    """
    line = output.strip().split("\n", 1)[0].strip()
    given = _normalize(line)
    for accepted in expected:
        want = _normalize(accepted)
        if given == want or re.match(re.escape(want) + r"(?![\w])(?!\.\d)", given):
            return Grade(True, line)
    return Grade(False, line)


def _check_text(expected: Any) -> str | None:
    if (
        isinstance(expected, list)
        and expected
        and all(isinstance(e, str) and _normalize(e) for e in expected)
    ):
        return None
    return "it must be a list with at least one text."


# -- number: the final number of a worked answer -------------------------------------------------------

_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def _grade_number(output: str, expected: float) -> Grade:
    """Use the number after the last “the answer is”, or the last number if that phrase is missing."""
    stated = re.findall(rf"answer is:?\s*({_NUMBER})", output, re.I)
    found = stated or re.findall(_NUMBER, output)
    if not found:
        return Grade(False, output.strip()[:80])
    value = float(found[-1].replace(",", "").replace("$", ""))
    return Grade(abs(value - float(expected)) <= 1e-6 * max(1.0, abs(float(expected))), found[-1])


def _check_number(expected: Any) -> str | None:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return None
    return "it must be a number."


# -- output: what a program prints ---------------------------------------------------------------------


def _grade_output(output: str, expected: str) -> Grade:
    """Exact and case-sensitive. Only the amount of space between parts is ignored."""
    line = output.strip().split("\n", 1)[0].strip()
    return Grade(_spacing(line) == _spacing(expected), line)


def _spacing(text: str) -> str:
    """`[4,16]` and `[4, 16]` are the same output, but `3 2` and `32` are not."""
    return re.sub(r"\s*([,\[\](){}:])\s*", r"\1", " ".join(text.split()))


def _check_output(expected: Any) -> str | None:
    return None if isinstance(expected, str) and expected.strip() else "it must be a text."


# -- choice: the letter of a multiple-choice answer ---------------------------------------------------


def _grade_choice(output: str, expected: str) -> Grade:
    """The answer begins with a letter that stands alone, as in “B”, “(B)” or “B. Paris”, or says “the answer
    is B”. In “A dog barks”, the A is no choice.
    """
    line = output.strip().split("\n", 1)[0].strip()
    found = re.match(r"\W*([A-Z])(?:\W*$|[.):*]+\s)", line) or re.search(
        r"answer is:?\W*([A-Z])(?:\W|$)", line, re.I
    )
    given = found.group(1).upper() if found else line[:80]
    return Grade(given == expected, given)


def _check_choice(expected: Any) -> str | None:
    if isinstance(expected, str) and re.fullmatch("[A-Z]", expected):
        return None
    return "it must be one capital letter."


GRADERS: dict[str, Grader] = {
    "text": Grader(_grade_text, _check_text, lambda e: " or ".join(e[:2])),
    "number": Grader(_grade_number, _check_number, lambda e: f"{e:g}"),
    "output": Grader(_grade_output, _check_output, str),
    "choice": Grader(_grade_choice, _check_choice, str),
}


def grade(grader: str, output: str, expected: Any) -> Grade:
    return GRADERS[grader].grade(output, expected)


def describe(grader: str, expected: Any) -> str:
    return GRADERS[grader].describe(expected)
