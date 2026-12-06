"""Phase 2 lightweight causal LM scorer (llama-cpp-python) with exact char/token alignment.

The model ONLY computes token log-probabilities (never generates text).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class TokenScore:
    """Log-probability and surprisal for one BPE token in the scored sentence."""

    token_index: int
    token_id: int
    raw_bytes: bytes
    text_piece: str
    byte_span: tuple[int, int]
    char_span: tuple[int, int]
    logprob: float
    surprisal: float


@dataclass(frozen=True)
class CharScore:
    """Surprisal aligned back to a single character index in the sentence.

    - When a character is split across multiple UTF-8 byte tokens, `surprisal`
      is the EXACT sum of those byte tokens' surprisals (chain rule).
    - When multiple characters are merged into a single BPE token (e.g. "城市"),
      `surprisal` is the per-character share (`token_surprisal / span_len`),
      while `span_surprisal` preserves the full un-divided token surprisal and
      `token_char_span` records the merged character range `(start, end)`.
    """

    char_index: int
    char: str
    surprisal: float
    span_surprisal: float
    token_char_span: tuple[int, int]
    is_merged_token: bool


@dataclass(frozen=True)
class CandidateProbe:
    """Zero-cost single-forward logit comparison result at one character position."""

    char_index: int
    best_delta: float | None  # max(logP(cand) - logP(current_span)) over single-token candidates
    best_candidate: str | None
    has_unprobed: bool


@dataclass
class SentenceScore:
    """Full scoring output for one sentence."""

    text: str
    total_logprob: float
    mean_surprisal_per_char: float
    mean_surprisal_per_token: float
    elapsed_ms: float
    tokens: list[TokenScore] = field(default_factory=list)
    chars: list[CharScore] = field(default_factory=list)


def softmax_scores(scores: Sequence[float], *, temperature: float = 1.0) -> list[float]:
    """Convert raw log-likelihood scores into relative probabilities via temperature softmax."""
    if not scores:
        return []
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = [s / temperature for s in scores]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


def align_token_logprobs_to_chars(
    text: str,
    token_ids: Sequence[int],
    token_bytes_list: Sequence[bytes],
    token_logprobs: Sequence[float],
) -> tuple[list[TokenScore], list[CharScore]]:
    """Map BPE token log-probabilities onto character positions via exact UTF-8 byte offsets."""
    if not (len(token_ids) == len(token_bytes_list) == len(token_logprobs)):
        raise ValueError("token_ids, token_bytes_list, and token_logprobs must have equal length")

    # Build character -> UTF-8 byte span table
    char_byte_spans: list[tuple[int, int]] = []
    byte_to_char: list[int] = []
    b_cursor = 0
    for ci, ch in enumerate(text):
        blen = len(ch.encode("utf-8"))
        char_byte_spans.append((b_cursor, b_cursor + blen))
        byte_to_char.extend([ci] * blen)
        b_cursor += blen

    total_bytes = b_cursor
    char_surprisal_acc = [0.0] * len(text)
    char_span_surprisal = [0.0] * len(text)
    char_token_span: list[tuple[int, int]] = [(i, i + 1) for i in range(len(text))]
    char_is_merged = [False] * len(text)

    token_scores: list[TokenScore] = []
    t_cursor = 0

    for ti, (tid, raw_b, lp) in enumerate(zip(token_ids, token_bytes_list, token_logprobs)):
        b0 = t_cursor
        b1 = t_cursor + len(raw_b)
        t_cursor = b1

        surprisal = -float(lp)
        # Find overlapping character indices
        clamped_b0 = min(b0, total_bytes)
        clamped_b1 = min(b1, total_bytes)
        if clamped_b0 < clamped_b1:
            c_start = byte_to_char[clamped_b0]
            c_end = byte_to_char[clamped_b1 - 1] + 1
        else:
            c_start = len(text)
            c_end = len(text)

        piece = raw_b.decode("utf-8", errors="replace")
        token_scores.append(
            TokenScore(
                token_index=ti,
                token_id=int(tid),
                raw_bytes=raw_b,
                text_piece=piece,
                byte_span=(b0, b1),
                char_span=(c_start, c_end),
                logprob=float(lp),
                surprisal=surprisal,
            )
        )

        span_len = c_end - c_start
        if span_len == 1:
            ci = c_start
            char_surprisal_acc[ci] += surprisal
            char_span_surprisal[ci] += surprisal
            char_token_span[ci] = (ci, ci + 1)
        elif span_len > 1:
            per_char = surprisal / span_len
            for ci in range(c_start, c_end):
                char_surprisal_acc[ci] += per_char
                char_span_surprisal[ci] = max(char_span_surprisal[ci], surprisal)
                char_token_span[ci] = (c_start, c_end)
                char_is_merged[ci] = True

    char_scores = [
        CharScore(
            char_index=ci,
            char=ch,
            surprisal=char_surprisal_acc[ci],
            span_surprisal=char_span_surprisal[ci],
            token_char_span=char_token_span[ci],
            is_merged_token=char_is_merged[ci],
        )
        for ci, ch in enumerate(text)
    ]

    return token_scores, char_scores


class LlamaCppScorer:
    """CPU-friendly causal LM scorer built on `llama-cpp-python`."""

    def __init__(
        self,
        model_path: str,
        *,
        n_ctx: int = 512,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        prefix: str = "\n",
        verbose: bool = False,
    ) -> None:
        try:
            import numpy as np
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency `llama-cpp-python`. Install it in WSL/Linux with:\n"
                "  pip install llama-cpp-python"
            ) from exc

        self._np = np
        self.model_path = str(model_path)
        self.prefix = prefix
        self.n_gpu_layers = n_gpu_layers
        threads = n_threads if n_threads is not None else min(os.cpu_count() or 4, 6)

        t0 = time.perf_counter()
        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=n_ctx,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            verbose=verbose,
        )
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

        # Ensure at least one leading prefix/BOS token exists so even token 0 of
        # the target sentence receives a conditional probability.
        prefix_tokens = self._llm.tokenize(
            prefix.encode("utf-8"), add_bos=True, special=True
        )
        if not prefix_tokens:
            bos = self._llm.token_bos()
            prefix_tokens = [bos] if bos >= 0 else self._llm.tokenize(b"\n", add_bos=False)
        self._prefix_tokens: list[int] = list(prefix_tokens)
        self._last_tokens: list[int] = []
        self._last_token_lps: list[float] = []
        self._sentence_lp_cache: dict[str, float] = {}
        self._piece_tok_cache: dict[str, list[int]] = {}
        self.score_calls: int = 0
        self.cache_hits: int = 0
        self.kv_prefix_reused_tokens: int = 0

    def clear_cache(self) -> None:
        """Reset per-sentence logprob cache (call between independent evaluations if desired)."""
        self._sentence_lp_cache.clear()
        self._last_tokens.clear()
        self._last_token_lps.clear()

    def _try_trim_kv_cache(self, keep_n: int) -> bool:
        """Trim llama.cpp KV cache back to `keep_n` tokens if supported by installed version."""
        ctx = getattr(self._llm, "_ctx", None)
        if ctx is None:
            return False
        for fn_name in ("kv_cache_seq_rm", "memory_seq_rm"):
            fn = getattr(ctx, fn_name, None)
            if callable(fn):
                try:
                    ok = fn(-1, keep_n, -1)
                    if ok is False:
                        return False
                    self._llm.n_tokens = keep_n
                    return True
                except Exception:
                    return False
        return False

    def _eval_and_score_tokens(self, full_tokens: list[int]) -> list[float]:
        """Evaluate `full_tokens` and return per-token logprobs for indices `1 .. len(full_tokens)-1`.

        Reuses KV cache + already-computed prefix token logprobs when sharing a prefix
        with the previous call. Falls back cleanly to full `reset() + eval()` if the
        installed `llama-cpp-python` version lacks KV trim support.
        """
        # Longest shared prefix (must leave at least 1 token after `keep_n` so row `common-1` is fresh)
        common = 0
        max_common = min(len(self._last_tokens), len(full_tokens) - 1)
        while common < max_common and self._last_tokens[common] == full_tokens[common]:
            common += 1

        # Re-evaluate from `keep_n = common - 1` so the logit row predicting `full_tokens[common]`
        # is freshly computed in this call, while logprobs for tokens `1 .. common-1` are reused.
        keep_n = common - 1
        if keep_n >= 1 and len(self._last_token_lps) >= keep_n and self._try_trim_kv_cache(keep_n):
            suffix = full_tokens[keep_n:]
            self._llm.eval(suffix)
            logits_matrix = self._get_logits_matrix()
            # Reused logprobs cover full_tokens[1 .. keep_n] (i.e. indices 0 .. keep_n-1 in lps)
            lps = list(self._last_token_lps[:keep_n])
            for pos in range(keep_n + 1, len(full_tokens)):
                row_idx = pos - 1
                lps.append(self._token_logprob_from_row(logits_matrix[row_idx], full_tokens[pos]))
            self._last_tokens = list(full_tokens)
            self._last_token_lps = lps
            self.kv_prefix_reused_tokens += keep_n
            return lps

        self._llm.reset()
        self._llm.eval(full_tokens)
        logits_matrix = self._get_logits_matrix()
        lps = [
            self._token_logprob_from_row(logits_matrix[pos - 1], full_tokens[pos])
            for pos in range(1, len(full_tokens))
        ]
        self._last_tokens = list(full_tokens)
        self._last_token_lps = lps
        return lps

    def _get_logits_matrix(self):
        scores = getattr(self._llm, "scores", None)
        if scores is not None:
            return scores
        eval_logits = getattr(self._llm, "eval_logits", None)
        if eval_logits is not None:
            return eval_logits
        raise RuntimeError(
            "Unable to access logits buffer (`scores` / `eval_logits`) on Llama instance."
        )

    def _row_lse(self, logits_row) -> tuple[object, float]:
        """Compute log-sum-exp for one logit row once so multiple candidate probes are O(1)."""
        np = self._np
        row = np.asarray(logits_row, dtype=np.float32)
        m = float(np.max(row))
        lse = m + float(np.log(np.sum(np.exp((row - m).astype(np.float64)))))
        return row, lse

    def _token_logprob_from_row(self, logits_row, target_id: int) -> float:
        """Compute exact log-softmax probability for a single target token ID without full-vocab copy."""
        row, lse = self._row_lse(logits_row)
        return float(row[target_id]) - lse

    def _tokenize_piece(self, piece: str) -> list[int]:
        cached = self._piece_tok_cache.get(piece)
        if cached is not None:
            return cached
        toks = list(self._llm.tokenize(piece.encode("utf-8"), add_bos=False, special=False))
        self._piece_tok_cache[piece] = toks
        return toks

    def probe_candidates_single_pass(
        self,
        text: str,
        candidates_by_pos: dict[int, Sequence[str]],
    ) -> tuple[SentenceScore, dict[int, CandidateProbe]]:
        """Score `text` in ONE forward pass and probe Top-K candidates directly from cached logits.

        Zero additional model forward passes are executed for probing!
        """
        t0 = time.perf_counter()
        if not text:
            empty = SentenceScore(
                text="",
                total_logprob=0.0,
                mean_surprisal_per_char=0.0,
                mean_surprisal_per_token=0.0,
                elapsed_ms=0.0,
            )
            return empty, {}

        text_tokens = list(
            self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        )
        full_tokens = self._prefix_tokens + text_tokens

        # Full pass so every position's logit row in `logits_matrix` is live and exact
        self._llm.reset()
        self._llm.eval(full_tokens)
        logits_matrix = self._get_logits_matrix()

        prefix_len = len(self._prefix_tokens)
        all_lps: list[float] = []
        row_cache: dict[int, tuple[object, float]] = {}

        for pos in range(1, len(full_tokens)):
            row_idx = pos - 1
            row, lse = self._row_lse(logits_matrix[row_idx])
            if row_idx >= prefix_len - 1:
                row_cache[row_idx] = (row, lse)
            all_lps.append(float(row[full_tokens[pos]]) - lse)

        self._last_tokens = list(full_tokens)
        self._last_token_lps = all_lps

        token_logprobs = all_lps[prefix_len - 1 :]
        total_lp = sum(token_logprobs)
        self._sentence_lp_cache[text] = total_lp
        self.score_calls += 1

        token_bytes = [self._detokenize_single(tid) for tid in text_tokens]
        token_scores, char_scores = align_token_logprobs_to_chars(
            text, text_tokens, token_bytes, token_logprobs
        )

        # Map exact character-start positions to their TokenScore (handles merged tokens & byte splits)
        start_char_to_token: dict[int, TokenScore] = {}
        for ts in token_scores:
            c0, c1 = ts.char_span
            if c0 < c1 and c0 not in start_char_to_token:
                start_char_to_token[c0] = ts

        probes: dict[int, CandidateProbe] = {}
        n_chars = len(char_scores)

        for char_idx, cand_list in candidates_by_pos.items():
            ts = start_char_to_token.get(char_idx)
            if ts is None:
                # Position is in the middle of a merged multi-char token
                probes[char_idx] = CandidateProbe(
                    char_index=char_idx,
                    best_delta=None,
                    best_candidate=None,
                    has_unprobed=True,
                )
                continue

            row_idx = prefix_len + ts.token_index - 1
            row, lse = row_cache[row_idx]
            best_delta: float | None = None
            best_cand: str | None = None
            has_unprobed = False

            for cand in cand_list:
                clen = len(cand)
                if clen == 0 or char_idx + clen > n_chars:
                    continue
                if text[char_idx : char_idx + clen] == cand:
                    continue
                cand_ids = self._tokenize_piece(cand)
                if len(cand_ids) != 1:
                    has_unprobed = True
                    continue

                cand_lp = float(row[cand_ids[0]]) - lse
                curr_lp = -sum(char_scores[j].surprisal for j in range(char_idx, char_idx + clen))
                delta = cand_lp - curr_lp
                if best_delta is None or delta > best_delta:
                    best_delta = delta
                    best_cand = cand

            probes[char_idx] = CandidateProbe(
                char_index=char_idx,
                best_delta=best_delta,
                best_candidate=best_cand,
                has_unprobed=has_unprobed,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sent_score = SentenceScore(
            text=text,
            total_logprob=total_lp,
            mean_surprisal_per_char=-total_lp / n_chars,
            mean_surprisal_per_token=-total_lp / max(len(text_tokens), 1),
            elapsed_ms=elapsed_ms,
            tokens=token_scores,
            chars=char_scores,
        )
        return sent_score, probes

    def _detokenize_single(self, token_id: int) -> bytes:
        try:
            return bytes(self._llm.detokenize([token_id], special=False))
        except TypeError:
            return bytes(self._llm.detokenize([token_id]))

    def score_sentence(self, text: str, *, align_chars: bool = True) -> SentenceScore:
        """Compute exact log-likelihood and per-character surprisal for `text`."""
        t0 = time.perf_counter()
        if not text:
            return SentenceScore(
                text="",
                total_logprob=0.0,
                mean_surprisal_per_char=0.0,
                mean_surprisal_per_token=0.0,
                elapsed_ms=0.0,
            )

        text_tokens = list(
            self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        )
        full_tokens = self._prefix_tokens + text_tokens

        all_lps = self._eval_and_score_tokens(full_tokens)
        prefix_len = len(self._prefix_tokens)
        # `all_lps[pos - 1]` corresponds to `full_tokens[pos]`; target tokens start at `pos = prefix_len`
        token_logprobs = all_lps[prefix_len - 1 :]

        total_lp = sum(token_logprobs)
        self._sentence_lp_cache[text] = total_lp
        self.score_calls += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        token_scores: list[TokenScore] = []
        char_scores: list[CharScore] = []
        if align_chars:
            token_bytes = [self._detokenize_single(tid) for tid in text_tokens]
            token_scores, char_scores = align_token_logprobs_to_chars(
                text, text_tokens, token_bytes, token_logprobs
            )

        return SentenceScore(
            text=text,
            total_logprob=total_lp,
            mean_surprisal_per_char=-total_lp / len(text),
            mean_surprisal_per_token=-total_lp / max(len(text_tokens), 1),
            elapsed_ms=elapsed_ms,
            tokens=token_scores,
            chars=char_scores,
        )

    def score_logprob(self, text: str) -> float:
        """Fast cached total log-likelihood for `text` (used heavily during Beam Search)."""
        if not text:
            return 0.0
        cached = self._sentence_lp_cache.get(text)
        if cached is not None:
            self.cache_hits += 1
            return cached

        text_tokens = list(
            self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        )
        full_tokens = self._prefix_tokens + text_tokens
        all_lps = self._eval_and_score_tokens(full_tokens)
        prefix_len = len(self._prefix_tokens)
        total_lp = sum(all_lps[prefix_len - 1 :])

        self._sentence_lp_cache[text] = total_lp
        self.score_calls += 1
        return total_lp

    def compare_candidates(
        self,
        candidates: Sequence[str],
        *,
        temperature: float = 2.5,
    ) -> list[tuple[str, float, float, float]]:
        """Score multiple candidate sentences and return sorted `(text, logprob, prob, ms)`."""
        scored = [self.score_sentence(c, align_chars=False) for c in candidates]
        probs = softmax_scores([s.total_logprob for s in scored], temperature=temperature)
        rows = [
            (s.text, s.total_logprob, p, s.elapsed_ms)
            for s, p in zip(scored, probs)
        ]
        rows.sort(key=lambda r: r[1], reverse=True)
        return rows
