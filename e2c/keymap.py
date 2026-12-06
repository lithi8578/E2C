"""Daqian (大千式標準注音) 1-to-1 keymap and syllable helpers."""

from __future__ import annotations

from dataclasses import dataclass

# 21 initials (聲母)
INITIALS_KEY_TO_ZHUYIN: dict[str, str] = {
    "1": "ㄅ",
    "q": "ㄆ",
    "a": "ㄇ",
    "z": "ㄈ",
    "2": "ㄉ",
    "w": "ㄊ",
    "s": "ㄋ",
    "x": "ㄌ",
    "e": "ㄍ",
    "d": "ㄎ",
    "c": "ㄏ",
    "r": "ㄐ",
    "f": "ㄑ",
    "v": "ㄒ",
    "5": "ㄓ",
    "t": "ㄔ",
    "g": "ㄕ",
    "b": "ㄖ",
    "y": "ㄗ",
    "h": "ㄘ",
    "n": "ㄙ",
}

# 3 medials (介音)
MEDIALS_KEY_TO_ZHUYIN: dict[str, str] = {
    "u": "ㄧ",
    "j": "ㄨ",
    "m": "ㄩ",
}

# 13 finals / rhymes (韻母)
FINALS_KEY_TO_ZHUYIN: dict[str, str] = {
    "8": "ㄚ",
    "i": "ㄛ",
    "k": "ㄜ",
    ",": "ㄝ",
    "9": "ㄞ",
    "o": "ㄟ",
    "l": "ㄠ",
    ".": "ㄡ",
    "0": "ㄢ",
    "p": "ㄣ",
    ";": "ㄤ",
    "/": "ㄥ",
    "-": "ㄦ",
}

# 5 tones (聲調) — space is 1st tone (陰平)
TONES_KEY_TO_ZHUYIN: dict[str, str] = {
    " ": "",
    "6": "ˊ",
    "3": "ˇ",
    "4": "ˋ",
    "7": "˙",
}

KEY_TO_ZHUYIN: dict[str, str] = {
    **INITIALS_KEY_TO_ZHUYIN,
    **MEDIALS_KEY_TO_ZHUYIN,
    **FINALS_KEY_TO_ZHUYIN,
    **TONES_KEY_TO_ZHUYIN,
}

ZHUYIN_TO_KEY: dict[str, str] = {
    v: k for k, v in KEY_TO_ZHUYIN.items() if v != ""
}
# Support explicit first-tone marker if present in some dictionaries
ZHUYIN_TO_KEY["ˉ"] = " "

VALID_ZHUYIN_KEYS: frozenset[str] = frozenset(KEY_TO_ZHUYIN.keys())
TONE_KEYS: frozenset[str] = frozenset(TONES_KEY_TO_ZHUYIN.keys())
PHONETIC_KEYS: frozenset[str] = VALID_ZHUYIN_KEYS - TONE_KEYS


@dataclass(frozen=True)
class SyllableToken:
    """One Daqian keystroke sequence representing a single Zhuyin syllable."""

    keys: str
    zhuyin: str


def split_keystrokes_to_syllables(raw_keys: str) -> list[SyllableToken]:
    """Split a continuous Daqian keystroke string into individual syllables.

    Each tone key (` `, `3`, `4`, `6`, `7`) terminates a syllable. If a trailing
    phonetic group has no explicit tone key (e.g., user forgot trailing space on
    a 1st-tone final character), it is treated as 1st tone (` `).
    """
    syllables: list[SyllableToken] = []
    buf: list[str] = []

    for ch in raw_keys.lower():
        if ch in PHONETIC_KEYS:
            buf.append(ch)
        elif ch in TONE_KEYS:
            if not buf:
                # Ignore stray tone keys without phonetic body
                continue
            buf.append(ch)
            key_seq = "".join(buf)
            zhuyin_str = "".join(KEY_TO_ZHUYIN[k] for k in buf)
            syllables.append(SyllableToken(keys=key_seq, zhuyin=zhuyin_str))
            buf.clear()
        else:
            # Non-Daqian character inside a Zhuyin segment: flush pending buffer
            if buf:
                buf.append(" ")
                key_seq = "".join(buf)
                zhuyin_str = "".join(KEY_TO_ZHUYIN[k] for k in buf)
                syllables.append(SyllableToken(keys=key_seq, zhuyin=zhuyin_str))
                buf.clear()

    if buf:
        buf.append(" ")
        key_seq = "".join(buf)
        zhuyin_str = "".join(KEY_TO_ZHUYIN[k] for k in buf)
        syllables.append(SyllableToken(keys=key_seq, zhuyin=zhuyin_str))

    return syllables


def keys_to_zhuyin(raw_keys: str, sep: str = " ") -> str:
    """Convert a Daqian keystroke string into space-separated Zhuyin syllables."""
    return sep.join(s.zhuyin for s in split_keystrokes_to_syllables(raw_keys))


def zhuyin_syllable_to_keys(syllable: str) -> str:
    """Convert a single Zhuyin syllable (e.g., 'ㄧㄥ', 'ㄨㄣˊ', '˙ㄉㄜ') to Daqian keys.

    Always emits a terminating tone key (` ` for 1st tone, `3/4/6/7` for others).
    Handles light tone `˙` placed at either the beginning or end of the syllable.
    """
    s = syllable.strip()
    if not s:
        return ""

    tone_key = " "
    body_chars: list[str] = []

    for ch in s:
        if ch in ("ˊ", "ˇ", "ˋ", "˙", "ˉ"):
            tone_key = ZHUYIN_TO_KEY[ch]
        elif ch in ZHUYIN_TO_KEY:
            body_chars.append(ZHUYIN_TO_KEY[ch])
        else:
            raise ValueError(f"Unknown Zhuyin symbol {ch!r} in syllable {syllable!r}")

    if not body_chars:
        raise ValueError(f"Empty phonetic body in syllable {syllable!r}")

    return "".join(body_chars) + tone_key


def zhuyin_list_to_keys(syllables: list[str]) -> str:
    """Convert a list of Zhuyin syllables into a continuous Daqian keystroke string."""
    return "".join(zhuyin_syllable_to_keys(s) for s in syllables if s.strip())
