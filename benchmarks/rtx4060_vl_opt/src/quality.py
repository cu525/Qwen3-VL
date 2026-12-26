"""Automated quality and accuracy regression checks for benchmark outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class QualityResult:
    matched_groups: int
    total_groups: int
    score: float
    passed: bool
    missing_groups: list[list[str]]


def evaluate_output_quality(
    output_text: str,
    expected_keyword_groups: list[list[str]],
) -> QualityResult:
    """Evaluate generated text against expected keyword alias groups.

    Each group in `expected_keyword_groups` is a list of acceptable aliases
    (e.g., `["2", "two"]`). A group counts as matched if any alias appears in
    the normalized output text.
    """
    if not expected_keyword_groups:
        return QualityResult(
            matched_groups=0,
            total_groups=0,
            score=1.0,
            passed=True,
            missing_groups=[],
        )

    norm_out = _normalize(output_text)
    norm_compact = norm_out.replace(" ", "")
    matched = 0
    missing: list[list[str]] = []

    for group in expected_keyword_groups:
        hit = False
        for alias in group:
            norm_alias = _normalize(alias)
            if norm_alias in norm_out or norm_alias.replace(" ", "") in norm_compact:
                hit = True
                break
        if hit:
            matched += 1
        else:
            missing.append(group)

    total = len(expected_keyword_groups)
    score = matched / total
    return QualityResult(
        matched_groups=matched,
        total_groups=total,
        score=round(score, 4),
        passed=(matched == total),
        missing_groups=missing,
    )
