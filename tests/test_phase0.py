"""Unit tests for Phase 0 modules (keymap, parser, OSC 52) — no libchewing required."""

from __future__ import annotations

import base64
import unittest

from e2c.clipboard import format_osc52
from e2c.keymap import (
    keys_to_zhuyin,
    split_keystrokes_to_syllables,
    zhuyin_list_to_keys,
    zhuyin_syllable_to_keys,
)
from e2c.parser import Segment, parse_input


class TestKeymap(unittest.TestCase):
    def test_example_english_digits_garbled(self) -> None:
        raw = "u/ jp6gj4y4xj04a83"
        syls = split_keystrokes_to_syllables(raw)
        self.assertEqual(
            [s.zhuyin for s in syls],
            ["ㄧㄥ", "ㄨㄣˊ", "ㄕㄨˋ", "ㄗˋ", "ㄌㄨㄢˋ", "ㄇㄚˇ"],
        )
        self.assertEqual(keys_to_zhuyin(raw), "ㄧㄥ ㄨㄣˊ ㄕㄨˋ ㄗˋ ㄌㄨㄢˋ ㄇㄚˇ")

    def test_roundtrip_zhuyin_to_keys(self) -> None:
        zhuyin = ["ㄧㄥ", "ㄨㄣˊ", "ㄕㄨˋ", "ㄗˋ", "ㄌㄨㄢˋ", "ㄇㄚˇ"]
        keys = zhuyin_list_to_keys(zhuyin)
        self.assertEqual(keys, "u/ jp6gj4y4xj04a83")
        self.assertEqual(keys_to_zhuyin(keys), " ".join(zhuyin))

    def test_light_tone_prefix_and_suffix(self) -> None:
        # g2pW places ˙ in front (˙ㄉㄜ); pypinyin/Daqian puts 7 at the end
        self.assertEqual(zhuyin_syllable_to_keys("˙ㄉㄜ"), "2k7")
        self.assertEqual(zhuyin_syllable_to_keys("ㄉㄜ˙"), "2k7")

    def test_trailing_first_tone_without_space(self) -> None:
        # User forgot trailing space on final 1st-tone syllable
        syls = split_keystrokes_to_syllables("u/ jp6u/")
        self.assertEqual([s.zhuyin for s in syls], ["ㄧㄥ", "ㄨㄣˊ", "ㄧㄥ"])


class TestParser(unittest.TestCase):
    def test_backtick_punctuation_and_english(self) -> None:
        segs = parse_input("rm4y7`,`u/ jp6`git status`")
        self.assertEqual(
            segs,
            [
                Segment(kind="zhuyin", text="rm4y7"),
                Segment(kind="literal", text=","),
                Segment(kind="zhuyin", text="u/ jp6"),
                Segment(kind="literal", text="git status"),
            ],
        )

    def test_unclosed_backtick_keeps_text(self) -> None:
        segs = parse_input("su3cl3`hello")
        self.assertEqual(
            segs,
            [
                Segment(kind="zhuyin", text="su3cl3"),
                Segment(kind="literal", text="hello"),
            ],
        )


class TestClipboardOSC52(unittest.TestCase):
    def test_osc52_plain(self) -> None:
        text = "英文數字亂碼"
        seq = format_osc52(text, tmux_passthrough=False)
        expected_b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self.assertEqual(seq, f"\033]52;c;{expected_b64}\007")

    def test_osc52_tmux(self) -> None:
        seq = format_osc52("測試", tmux_passthrough=True)
        self.assertTrue(seq.startswith("\033Ptmux;\033\033]52;c;"))
        self.assertTrue(seq.endswith("\007\033\\"))


if __name__ == "__main__":
    unittest.main()
