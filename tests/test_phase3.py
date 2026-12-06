"""Unit tests for Phase 3 Lattice Beam Search (uses deterministic mock scorer, no GGUF needed)."""

from __future__ import annotations

import unittest

from e2c.beam_decoder import (
    EXP_3A_CHAR_ONLY,
    EXP_3B_PHRASE_SPREAD,
    EXP_3C_WITH_PRIOR,
    rerank_decode_result,
)
from e2c.chewing_engine import ChunkResult, DecodeResult, PositionCandidates
from e2c.keymap import SyllableToken
from e2c.lm_scorer import CharScore, SentenceScore
from e2c.parser import Segment


class _MockScorer:
    """Deterministic mock scorer returning pre-specified char surprisals and sentence scores."""

    def __init__(
        self,
        base_chars: list[CharScore],
        sentence_scores: dict[str, float],
        default_penalty: float = -80.0,
    ) -> None:
        self._base_chars = base_chars
        self._sentence_scores = sentence_scores
        self._default_penalty = default_penalty
        self.score_calls = 0

    def score_sentence(self, text: str, *, align_chars: bool = True) -> SentenceScore:
        self.score_calls += 1
        lp = self._sentence_scores.get(text, self._default_penalty)
        return SentenceScore(
            text=text,
            total_logprob=lp,
            mean_surprisal_per_char=-lp / max(len(text), 1),
            mean_surprisal_per_token=-lp / max(len(text), 1),
            elapsed_ms=0.1,
            chars=self._base_chars if align_chars else [],
        )

    def score_logprob(self, text: str) -> float:
        self.score_calls += 1
        if text in self._sentence_scores:
            return self._sentence_scores[text]
        # Give partial prefixes of high-scoring targets reasonable intermediate scores
        best_prefix = self._default_penalty
        for target, val in self._sentence_scores.items():
            if target.startswith(text):
                best_prefix = max(best_prefix, val * (len(text) / max(len(target), 1)))
        return best_prefix


class TestPhase3BeamDecoder(unittest.TestCase):
    def test_phrase_rescue_chengshi_vs_chengshi(self) -> None:
        """h01 case: '我寫了一各城市' -> Exp 3B rescues '我寫了一個程式' via phrase candidates."""
        default_text = "我寫了一各城市"
        positions = [
            PositionCandidates(0, "我", SyllableToken("ji3", "ㄨㄛˇ"), [], ["我"]),
            PositionCandidates(1, "寫", SyllableToken("vu,3", "ㄒㄧㄝˇ"), [], ["寫"]),
            PositionCandidates(2, "了", SyllableToken("xk7", "ㄌㄜ˙"), [], ["了"]),
            PositionCandidates(3, "一", SyllableToken("u ", "ㄧ"), [], ["一"]),
            PositionCandidates(4, "各", SyllableToken("ek4", "ㄍㄜˋ"), ["各城市"], ["個", "各", "鉻"]),
            # '程式' is phrase rank 2, while single char '式' is buried at rank 12 (outside top-3!)
            PositionCandidates(
                5, "城", SyllableToken("t/6", "ㄔㄥˊ"), ["城市", "程式", "成事"], ["成", "程", "承", "城"]
            ),
            PositionCandidates(
                6,
                "市",
                SyllableToken("g4", "ㄕˋ"),
                [],
                ["市", "是", "事", "世", "士", "勢", "識", "室", "示", "試", "視", "式"],
            ),
        ]
        dec = DecodeResult(
            raw_input="ji3vu,3xk7u ek4t/6g4",
            default_text=default_text,
            segments=[ChunkResult("ji3vu,3xk7u ek4t/6g4", default_text, positions)],
        )

        # Surprisals modeled after real Phase 2 Qwen2.5-0.5B measurements
        base_chars = [
            CharScore(0, "我", 2.0, 2.0, (0, 1), False),
            CharScore(1, "寫", 2.0, 2.0, (1, 2), False),
            CharScore(2, "了", 0.6, 1.2, (2, 4), True),
            CharScore(3, "一", 0.6, 1.2, (2, 4), True),
            CharScore(4, "各", 16.0, 16.0, (4, 5), False),
            CharScore(5, "城", 4.95, 9.9, (5, 7), True),  # eff = 9.9/sqrt(2) = 7.0 -> Tier 1 (top 3!)
            CharScore(6, "市", 4.95, 9.9, (5, 7), True),
        ]
        scorer = _MockScorer(
            base_chars=base_chars,
            sentence_scores={
                "我寫了一個程式": -22.0,
                "我寫了一個城市": -32.0,
                "我寫了一個成事": -36.0,
                "我寫了一各城市": -48.0,
            },
        )

        # Exp 3A (single-char only, top-3 at Tier 1) cannot reach rank-12 '式'
        res_3a = rerank_decode_result(dec, scorer, EXP_3A_CHAR_ONLY)
        self.assertNotEqual(res_3a.best_text, "我寫了一個程式")

        # Exp 3B (phrase candidates + neighbor spread) cleanly rescues '我寫了一個程式'!
        res_3b = rerank_decode_result(dec, scorer, EXP_3B_PHRASE_SPREAD)
        self.assertEqual(res_3b.best_text, "我寫了一個程式")
        self.assertAlmostEqual(sum(c.prob for c in res_3b.candidates), 1.0, places=5)

        # Exp 3C (+ prior weight) also rescues it cleanly
        res_3c = rerank_decode_result(dec, scorer, EXP_3C_WITH_PRIOR)
        self.assertEqual(res_3c.best_text, "我寫了一個程式")

    def test_backward_spread_from_literal_rescues_zai_linux(self) -> None:
        """c03 case: '我不想再Linux' where '再' has low surprisal (2.8) but 'Linux' spikes (15.6)."""
        seg1_positions = [
            PositionCandidates(0, "我", SyllableToken("ji3", "ㄨㄛˇ"), [], ["我"]),
            PositionCandidates(1, "不", SyllableToken("1j4", "ㄅㄨˋ"), [], ["不", "部"]),
            PositionCandidates(2, "想", SyllableToken("vu;3", "ㄒㄧㄤˇ"), [], ["想", "響"]),
            PositionCandidates(3, "再", SyllableToken("y94", "ㄗㄞˋ"), [], ["在", "再", "載"]),
        ]
        dec = DecodeResult(
            raw_input="ji31j4vu;3y94`Linux`",
            default_text="我不想再Linux",
            segments=[
                ChunkResult("ji31j4vu;3y94", "我不想再", seg1_positions),
                Segment(kind="literal", text="Linux"),
            ],
        )

        base_chars = [
            CharScore(0, "我", 2.0, 2.0, (0, 1), False),
            CharScore(1, "不", 1.5, 1.5, (1, 2), False),
            CharScore(2, "想", 2.0, 2.0, (2, 3), False),
            CharScore(3, "再", 2.84, 2.84, (3, 4), False),  # Below t_low=5.5!
            CharScore(4, "L", 3.12, 15.62, (4, 9), True),  # eff = 15.62/sqrt(5) = 6.99 >= t_low!
            CharScore(5, "i", 3.12, 15.62, (4, 9), True),
            CharScore(6, "n", 3.12, 15.62, (4, 9), True),
            CharScore(7, "u", 3.12, 15.62, (4, 9), True),
            CharScore(8, "x", 3.12, 15.62, (4, 9), True),
        ]
        scorer = _MockScorer(
            base_chars=base_chars,
            sentence_scores={
                "我不想在Linux": -30.0,
                "我不想再Linux": -38.5,
            },
        )

        # Exp 3A (no backward spread) misses '再' because its own surprisal is only 2.84
        res_3a = rerank_decode_result(dec, scorer, EXP_3A_CHAR_ONLY)
        self.assertEqual(res_3a.best_text, "我不想再Linux")

        # Exp 3B (spread_backward=1 from literal 'Linux') triggers pos 3 and rescues '在'!
        res_3b = rerank_decode_result(dec, scorer, EXP_3B_PHRASE_SPREAD)
        self.assertEqual(res_3b.best_text, "我不想在Linux")
        self.assertIn(3, res_3b.expanded_tiers)


if __name__ == "__main__":
    unittest.main()
