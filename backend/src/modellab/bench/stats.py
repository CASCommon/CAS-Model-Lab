"""The small amount of statistics a benchmark needs to be honest about its uncertainty."""

from __future__ import annotations

from math import sqrt


def wilson(passed: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for a pass rate. Unlike the textbook formula it behaves at 0%, 100% and small counts."""
    if total == 0:
        return 0.0, 1.0
    rate = passed / total
    spread = z * z / total
    middle = (rate + spread / 2) / (1 + spread)
    half = z * sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, middle - half), min(1.0, middle + half)


def paired_p_value(only_first: int, only_second: int) -> float:
    """Exact McNemar test for two models that answered the same questions.

    Only questions where exactly one model was right say anything about which is better. If the models were
    equally good, each such question would be a coin toss. This is the chance of a split at least this
    uneven.
    """
    n = only_first + only_second
    if n == 0:
        return 1.0
    ways = total = 1  # ways to choose k of n, one after the other, because n can be several thousand
    for k in range(min(only_first, only_second)):
        ways = ways * (n - k) // (k + 1)
        total += ways
    return min(1.0, 2 * total / 2**n)


def median(values: list[float]) -> float | None:
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
