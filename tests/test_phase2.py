"""Unit tests for Phase 2 LM scorer alignment & softmax helpers (no GGUF model required)."""

from __future__ import annotations

import math
import unittest

from e2c.lm_scorer import align_token_logprobs_to_chars, softmax_scores


class TestAlignmentAndSoftmax(unittest.TestCase):
    def test_single_char_tokens(self) -> None:
        text = "我寫了"
        tok_ids = [1, 2, 3]
        tok_bytes = [c.encode("utf-8") for c in text]
        tok_lps = [-1.0, -2.5, -0.5]

        t_scores, c_scores = align_token_logprobs_to_chars(text, tok_ids, tok_bytes, tok_lps)
        self.assertEqual(len(t_scores), 3)
        self.assertEqual(len(c_scores), 3)
        self.assertAlmostEqual(c_scores[0].surprisal, 1.0)
        self.assertAlmostEqual(c_scores[1].surprisal, 2.5)
        self.assertAlmostEqual(c_scores[2].surprisal, 0.5)
        self.assertFalse(any(c.is_merged_token for c in c_scores))

    def test_split_utf8_byte_tokens_sum_exact(self) -> None:
        # Rare char split into 3 separate UTF-8 byte tokens
        text = "我苺"
        b0 = "我".encode("utf-8")
        b_rare = "苺".encode("utf-8")
        self.assertEqual(len(b_rare), 3)
        tok_bytes = [b0, b_rare[:1], b_rare[1:2], b_rare[2:]]
        tok_ids = [10, 11, 12, 13]
        tok_lps = [-1.0, -3.0, -1.5, -0.5]

        _, c_scores = align_token_logprobs_to_chars(text, tok_ids, tok_bytes, tok_lps)
        self.assertAlmostEqual(c_scores[0].surprisal, 1.0)
        # Exact chain-rule sum: 3.0 + 1.5 + 0.5 = 5.0
        self.assertAlmostEqual(c_scores[1].surprisal, 5.0)
        self.assertAlmostEqual(c_scores[1].span_surprisal, 5.0)
        self.assertFalse(c_scores[1].is_merged_token)

    def test_merged_multichar_token(self) -> None:
        # "城市" merged as 1 BPE token
        text = "一個城市"
        tok_bytes = ["一個".encode("utf-8"), "城市".encode("utf-8")]
        tok_ids = [100, 200]
        tok_lps = [-2.0, -9.0]

        _, c_scores = align_token_logprobs_to_chars(text, tok_ids, tok_bytes, tok_lps)
        self.assertTrue(c_scores[2].is_merged_token)
        self.assertTrue(c_scores[3].is_merged_token)
        self.assertEqual(c_scores[2].token_char_span, (2, 4))
        self.assertAlmostEqual(c_scores[2].surprisal, 4.5)
        self.assertAlmostEqual(c_scores[2].span_surprisal, 9.0)

    def test_mixed_ascii_and_cjk(self) -> None:
        text = "用Python寫"
        tok_bytes = ["用".encode("utf-8"), b"Python", "寫".encode("utf-8")]
        tok_ids = [1, 2, 3]
        tok_lps = [-1.2, -3.6, -2.0]

        _, c_scores = align_token_logprobs_to_chars(text, tok_ids, tok_bytes, tok_lps)
        self.assertEqual(len(c_scores), len(text))
        self.assertAlmostEqual(c_scores[0].surprisal, 1.2)
        self.assertAlmostEqual(c_scores[-1].surprisal, 2.0)
        self.assertEqual(c_scores[1].token_char_span, (1, 7))

    def test_softmax_temperature(self) -> None:
        p1 = softmax_scores([-10.0, -15.0], temperature=1.0)
        p3 = softmax_scores([-10.0, -15.0], temperature=3.0)
        self.assertAlmostEqual(sum(p1), 1.0)
        self.assertAlmostEqual(sum(p3), 1.0)
        # Higher temperature produces smoother (less extreme) distribution
        self.assertGreater(p1[0], p3[0])
        self.assertGreater(p3[1], p1[1])
        self.assertAlmostEqual(p1[0], 1.0 / (1.0 + math.exp(-5.0)))


if __name__ == "__main__":
    unittest.main()
