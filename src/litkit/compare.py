"""Value comparison shared by review (do two reviewers agree?) and evaluation (does a
prediction match gold?). A comparator is `compare(a, b, field) -> bool`; field is the
ExtractionField when known, else None. Pass your own for study-specific rules (units,
rounding, synonyms).
"""
from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from typing import Any

from litkit.schemas import ExtractionField

Comparator = Callable[[Any, Any, ExtractionField | None], bool]


def normalize_text(s: str) -> str:
    """Unicode NFKC, case folding, whitespace collapsed: the one text normalization used
    wherever LitKit compares wording."""
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def exact_compare(a: Any, b: Any, field: ExtractionField | None = None) -> bool:
    """Equal values of the same type (True never equals 1)."""
    return type(a) is type(b) and a == b


def normalized_compare(a: Any, b: Any, field: ExtractionField | None = None) -> bool:
    """Default. Text: equal after Unicode normalization, case folding and whitespace
    collapsing; numbers: equal (int and float alike); booleans: equal; lists: the same
    elements in any order (elements compared the same way); None only equals None."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return normalize_text(a) == normalize_text(b)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        rest = list(b)
        for x in a:
            match = next((i for i, y in enumerate(rest) if normalized_compare(x, y, field)), None)
            if match is None:
                return False
            rest.pop(match)
        return True
    return a == b


def tolerant_compare(rel_tol: float = 0.0, abs_tol: float = 0.0) -> Comparator:
    """normalized_compare, with numbers equal within math.isclose(rel_tol, abs_tol)."""

    def compare(a: Any, b: Any, field: ExtractionField | None = None) -> bool:
        numeric = (isinstance(a, int | float) and not isinstance(a, bool)
                   and isinstance(b, int | float) and not isinstance(b, bool))
        if numeric:
            return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            rest = list(b)
            for x in a:
                match = next((i for i, y in enumerate(rest) if compare(x, y, field)), None)
                if match is None:
                    return False
                rest.pop(match)
            return True
        return normalized_compare(a, b, field)

    return compare
