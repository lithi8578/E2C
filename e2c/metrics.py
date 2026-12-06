"""Shared evaluation metrics (both strict match and pronoun-equivalent match)."""

from __future__ import annotations

# Phonetic-ambiguous pronouns in Taiwan Mandarin (identical Zhuyin: ㄊㄚ / ㄋㄧˇ)
PRONOUN_EQUIV_SETS: tuple[frozenset[str], ...] = (
    frozenset({"他", "她"}),
    frozenset({"你", "妳"}),
)


def chars_equivalent(a: str, b: str, *, ignore_pronouns: bool = False) -> bool:
    """Check if two characters match (optionally treating 他/她 and 你/妳 as equivalent)."""
    if a == b:
        return True
    if not ignore_pronouns:
        return False
    return any(a in group and b in group for group in PRONOUN_EQUIV_SETS)


def sentences_equivalent(pred: str, gold: str, *, ignore_pronouns: bool = False) -> bool:
    """Check if two sentences match character-by-character."""
    if pred == gold:
        return True
    if not ignore_pronouns or len(pred) != len(gold):
        return False
    return all(chars_equivalent(a, b, ignore_pronouns=True) for a, b in zip(pred, gold))


def count_char_matches(pred: str, gold: str, *, ignore_pronouns: bool = False) -> tuple[int, int]:
    """Return `(matched_chars, total_gold_chars)`."""
    n = len(gold)
    m = min(len(pred), n)
    matched = sum(
        1
        for a, b in zip(pred[:m], gold[:m])
        if chars_equivalent(a, b, ignore_pronouns=ignore_pronouns)
    )
    return matched, n
