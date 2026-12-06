"""Phase 3 Lattice Beam Search decoder combining libchewing candidates + LM log-likelihood."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

from .chewing_engine import ChunkResult, DecodeResult, PositionCandidates
from .lm_scorer import CandidateProbe, SentenceScore, softmax_scores
from .parser import Segment


class ScorerProtocol(Protocol):
    """Minimal scoring interface (satisfied by LlamaCppScorer, KenLM, or unit-test mocks)."""

    def score_sentence(self, text: str, *, align_chars: bool = True) -> SentenceScore: ...
    def score_logprob(self, text: str) -> float: ...


@dataclass(frozen=True)
class BeamConfig:
    """Hyperparameters controlling Phase 3 expansion strategies (Exp 3A / 3B / 3C / 3D)."""

    name: str = "exp3d_logit_probe_top3"
    # "surprisal" (Exp 3A/3B/3C) or "logit_probe" (Exp 3D: zero-cost single-forward candidate diff)
    detection_mode: str = "surprisal"
    # Surprisal thresholds (nats) used in "surprisal" mode
    t_low: float = 5.5
    t_high: float = 9.0
    # Logit-probe parameters used in "logit_probe" mode (Exp 3D)
    probe_delta_threshold: float = -0.5
    lookahead_surprisal: float = 8.5
    unprobed_fallback_surprisal: float = 9.0
    # Candidate fan-out limits
    top_k_low: int = 3
    top_k_high: int = 20
    # Phrase-level candidates & neighbor spread (Exp 3A sets all three to False/0)
    use_phrases: bool = True
    max_phrases_low: int = 3
    max_phrases_high: int = 8
    spread_backward: int = 1
    spread_forward: int = 1
    # Safety cap on how many Zhuyin positions can branch in one sentence
    max_expanded_positions: int = 8
    # Beam search width and optional libchewing rank prior weight (Exp 3C / 3D)
    beam_width: int = 6
    prior_weight: float = 0.0
    # Output formatting
    temperature: float = 2.5
    top_n: int = 5


# Preset configs matching Phase 3 experimental plan
EXP_3A_CHAR_ONLY = BeamConfig(
    name="exp3a_char_only",
    detection_mode="surprisal",
    t_low=5.5,
    t_high=9.0,
    top_k_low=3,
    top_k_high=20,
    use_phrases=False,
    spread_backward=0,
    spread_forward=0,
    max_expanded_positions=8,
    beam_width=6,
    prior_weight=0.0,
)

EXP_3B_PHRASE_SPREAD = BeamConfig(
    name="exp3b_phrase_spread",
    detection_mode="surprisal",
    t_low=5.5,
    t_high=9.0,
    top_k_low=3,
    top_k_high=20,
    use_phrases=True,
    max_phrases_low=3,
    max_phrases_high=8,
    spread_backward=1,
    spread_forward=1,
    max_expanded_positions=8,
    beam_width=6,
    prior_weight=0.0,
)

EXP_3C_WITH_PRIOR = BeamConfig(
    name="exp3c_phrase_prior",
    detection_mode="surprisal",
    t_low=5.5,
    t_high=9.0,
    top_k_low=3,
    top_k_high=20,
    use_phrases=True,
    max_phrases_low=3,
    max_phrases_high=8,
    spread_backward=1,
    spread_forward=1,
    max_expanded_positions=8,
    beam_width=6,
    prior_weight=0.35,
)

# New fast flagship preset: zero-cost single-forward logit comparison + Top-3 only + lookahead
EXP_3D_LOGIT_PROBE_TOP3 = BeamConfig(
    name="exp3d_logit_probe_top3",
    detection_mode="logit_probe",
    probe_delta_threshold=-0.5,
    lookahead_surprisal=8.5,
    unprobed_fallback_surprisal=9.0,
    top_k_low=3,
    top_k_high=3,
    use_phrases=True,
    max_phrases_low=3,
    max_phrases_high=3,
    spread_backward=0,
    spread_forward=0,
    max_expanded_positions=6,
    beam_width=4,
    prior_weight=0.35,
)


@dataclass(frozen=True)
class RankedCandidate:
    """One ranked full-sentence hypothesis returned by the decoder."""

    text: str
    score: float
    lm_logprob: float
    prior_score: float
    prob: float


@dataclass
class BeamDecodeResult:
    """Full output of Phase 3 decoding for one input line."""

    default_text: str
    best_text: str
    candidates: list[RankedCandidate]
    expanded_tiers: dict[int, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    lm_eval_count: int = 0


@dataclass
class _FlatSlot:
    sent_idx: int
    default_char: str
    is_zhuyin: bool
    pos_cands: PositionCandidates | None
    chunk_end: int


def _flatten_decode_result(decode_res: DecodeResult) -> list[_FlatSlot]:
    slots: list[_FlatSlot] = []
    offset = 0
    for seg in decode_res.segments:
        if isinstance(seg, Segment):
            for ch in seg.text:
                slots.append(
                    _FlatSlot(
                        sent_idx=offset,
                        default_char=ch,
                        is_zhuyin=False,
                        pos_cands=None,
                        chunk_end=offset + 1,
                    )
                )
                offset += 1
        else:
            assert isinstance(seg, ChunkResult)
            chunk_len = len(seg.default_text)
            chunk_end = offset + chunk_len
            for local_idx, ch in enumerate(seg.default_text):
                pos_cands = seg.positions[local_idx] if local_idx < len(seg.positions) else None
                slots.append(
                    _FlatSlot(
                        sent_idx=offset,
                        default_char=ch,
                        is_zhuyin=True,
                        pos_cands=pos_cands,
                        chunk_end=chunk_end,
                    )
                )
                offset += 1
    return slots


def _effective_surprisals(base_score: SentenceScore) -> list[float]:
    eff_scores: list[float] = []
    for cs in base_score.chars:
        if cs.is_merged_token:
            span_len = max(cs.token_char_span[1] - cs.token_char_span[0], 1)
            eff = cs.span_surprisal / math.sqrt(span_len)
        else:
            eff = cs.surprisal
        eff_scores.append(eff)
    return eff_scores


def _select_suspicious_tiers_logit_probe(
    slots: list[_FlatSlot],
    base_score: SentenceScore,
    probes: dict[int, CandidateProbe],
    config: BeamConfig,
) -> dict[int, int]:
    """Select positions to expand using zero-cost logit candidate contrast + lookahead."""
    n = len(slots)
    if len(base_score.chars) != n:
        return {}

    eff_scores = _effective_surprisals(base_score)
    tiers: dict[int, int] = {}
    priority: dict[int, float] = {}

    for i in range(n):
        if slots[i].is_zhuyin:
            probe = probes.get(i)
            if probe is not None:
                # Signal 1: Another Top-K candidate beats (or nearly ties) current text on left context
                if probe.best_delta is not None and probe.best_delta >= config.probe_delta_threshold:
                    tiers[i] = 1
                    priority[i] = max(priority.get(i, -1e9), probe.best_delta + 5.0)
                # Signal 3: Multi-byte / unprobed candidate fallback when surprisal is very high
                elif probe.has_unprobed and eff_scores[i] >= config.unprobed_fallback_surprisal:
                    tiers[i] = 1
                    priority[i] = max(priority.get(i, -1e9), eff_scores[i] - config.unprobed_fallback_surprisal)

        # Signal 2: Backward-1 lookahead (catches "我不想再Linux" where right token spikes)
        if eff_scores[i] >= config.lookahead_surprisal and i - 1 >= 0 and slots[i - 1].is_zhuyin:
            prev_i = i - 1
            tiers[prev_i] = 1
            priority[prev_i] = max(priority.get(prev_i, -1e9), eff_scores[i] - config.lookahead_surprisal)

    if config.max_expanded_positions > 0 and len(tiers) > config.max_expanded_positions:
        ranked = sorted(tiers.keys(), key=lambda idx: priority.get(idx, 0.0), reverse=True)
        keep = set(ranked[: config.max_expanded_positions])
        tiers = {idx: tiers[idx] for idx in sorted(keep)}

    return tiers


def _select_suspicious_tiers(
    slots: list[_FlatSlot],
    base_score: SentenceScore,
    config: BeamConfig,
) -> dict[int, int]:
    """Assign expansion tier (1 = top_k_low, 2 = top_k_high) to suspicious Zhuyin positions."""
    n = len(slots)
    if len(base_score.chars) != n:
        return {}

    eff_scores = _effective_surprisals(base_score)
    tiers: dict[int, int] = {}

    # 1. Direct threshold triggers
    for i, eff in enumerate(eff_scores):
        if eff < config.t_low:
            continue
        tier = 2 if eff >= config.t_high else 1

        if slots[i].is_zhuyin:
            tiers[i] = max(tiers.get(i, 0), tier)

        # 2. Neighbor spread (note: even a high-surprisal literal like "Linux"
        # spreads backward to catch preceding homophones like "再" -> "在"!)
        for d in range(1, config.spread_backward + 1):
            j = i - d
            if j >= 0 and slots[j].is_zhuyin:
                tiers[j] = max(tiers.get(j, 0), 1)
        for d in range(1, config.spread_forward + 1):
            j = i + d
            if j < n and slots[j].is_zhuyin:
                tiers[j] = max(tiers.get(j, 0), 1)

    # 3. Cap total expanded positions on long sentences to bound latency
    if config.max_expanded_positions > 0 and len(tiers) > config.max_expanded_positions:
        ranked_indices = sorted(
            tiers.keys(),
            key=lambda idx: (tiers[idx], eff_scores[idx]),
            reverse=True,
        )
        keep = set(ranked_indices[: config.max_expanded_positions])
        tiers = {idx: tiers[idx] for idx in sorted(keep)}

    return tiers


def _options_for_slot(
    slot: _FlatSlot,
    tier: int,
    config: BeamConfig,
) -> list[tuple[str, int, float]]:
    """Return candidate transitions `(text_piece, step_len, prior_delta)` starting at `slot`.

    Always includes the default single character so the default path is never lost.
    """
    if not slot.is_zhuyin or tier == 0 or slot.pos_cands is None:
        return [(slot.default_char, 1, 0.0)]

    pos_cands = slot.pos_cands
    max_chars = config.top_k_high if tier >= 2 else config.top_k_low
    max_phrases = config.max_phrases_high if tier >= 2 else config.max_phrases_low

    options: list[tuple[str, int, float]] = []
    seen: set[str] = set()

    def _prior(rank_1based: int, is_default: bool = False) -> float:
        if config.prior_weight == 0.0:
            return 0.0
        # Small gentle bonus for higher-ranked libchewing candidates
        val = -config.prior_weight * math.log(max(rank_1based, 1))
        if is_default:
            val += config.prior_weight * 0.25
        return val

    # 1. Always allow keeping the default char
    default_rank = (
        pos_cands.char_candidates.index(slot.default_char) + 1
        if slot.default_char in pos_cands.char_candidates
        else max_chars + 1
    )
    options.append((slot.default_char, 1, _prior(default_rank, is_default=True)))
    seen.add(slot.default_char)

    # 2. Single-character candidates
    for rank, ch in enumerate(pos_cands.char_candidates[:max_chars], start=1):
        if len(ch) == 1 and ch not in seen:
            seen.add(ch)
            options.append((ch, 1, _prior(rank)))

    # 3. Multi-character phrase candidates (within same Zhuyin chunk)
    if config.use_phrases and max_phrases > 0:
        max_span = slot.chunk_end - slot.sent_idx
        for rank, phrase in enumerate(pos_cands.phrase_candidates[:max_phrases], start=1):
            plen = len(phrase)
            if 1 < plen <= max_span and phrase not in seen:
                seen.add(phrase)
                # Slightly favor valid multi-char dictionary phrases when prior_weight > 0
                options.append((phrase, plen, _prior(rank)))

    return options


def rerank_decode_result(
    decode_res: DecodeResult,
    scorer: ScorerProtocol,
    config: BeamConfig = EXP_3D_LOGIT_PROBE_TOP3,
) -> BeamDecodeResult:
    """Run 2-pass detection (logit-probe or surprisal) + position-indexed lattice Beam Search."""
    t0 = time.perf_counter()
    default_text = decode_res.default_text
    if not default_text:
        return BeamDecodeResult(
            default_text="",
            best_text="",
            candidates=[],
            expanded_tiers={},
            elapsed_ms=0.0,
            lm_eval_count=0,
        )

    # Safety check: if libchewing dropped a syllable (e.g. invalid light tone), avoid misaligned edits
    has_mismatch = any(
        isinstance(seg, ChunkResult) and seg.length_mismatch for seg in decode_res.segments
    )
    if has_mismatch:
        base_score = scorer.score_sentence(default_text, align_chars=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cand = RankedCandidate(
            text=default_text,
            score=base_score.total_logprob,
            lm_logprob=base_score.total_logprob,
            prior_score=0.0,
            prob=1.0,
        )
        return BeamDecodeResult(
            default_text=default_text,
            best_text=default_text,
            candidates=[cand],
            expanded_tiers={},
            elapsed_ms=elapsed_ms,
            lm_eval_count=1,
        )

    before_calls = getattr(scorer, "score_calls", 0)
    slots = _flatten_decode_result(decode_res)
    L = len(slots)

    probe_fn = getattr(scorer, "probe_candidates_single_pass", None)
    if config.detection_mode == "logit_probe" and callable(probe_fn):
        candidates_by_pos: dict[int, list[str]] = {}
        for slot in slots:
            if not slot.is_zhuyin or slot.pos_cands is None:
                continue
            cands: list[str] = list(slot.pos_cands.char_candidates[: config.top_k_low])
            if config.use_phrases and config.max_phrases_low > 0:
                max_span = slot.chunk_end - slot.sent_idx
                for ph in slot.pos_cands.phrase_candidates[: config.max_phrases_low]:
                    if 1 < len(ph) <= max_span:
                        cands.append(ph)
            candidates_by_pos[slot.sent_idx] = cands
        base_score, probes = probe_fn(default_text, candidates_by_pos)
        tiers = _select_suspicious_tiers_logit_probe(slots, base_score, probes, config)
    else:
        base_score = scorer.score_sentence(default_text, align_chars=True)
        tiers = _select_suspicious_tiers(slots, base_score, config)
    if not tiers:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cand = RankedCandidate(
            text=default_text,
            score=base_score.total_logprob,
            lm_logprob=base_score.total_logprob,
            prior_score=0.0,
            prob=1.0,
        )
        return BeamDecodeResult(
            default_text=default_text,
            best_text=default_text,
            candidates=[cand],
            expanded_tiers={},
            elapsed_ms=elapsed_ms,
            lm_eval_count=getattr(scorer, "score_calls", 0) - before_calls,
        )

    # Position-indexed beam table:
    # beams[pos] maps `prefix_text -> best_prior_sum`
    beams: dict[int, dict[str, float]] = {0: {"": 0.0}}

    for pos in range(L):
        layer = beams.pop(pos, None)
        if not layer:
            continue

        # Lazy pruning: ONLY invoke LM scoring when this position actually exceeds beam_width!
        if len(layer) > config.beam_width:
            scored_prefixes: list[tuple[float, str, float]] = []
            # Sort lexicographically so consecutive evaluations maximize KV-cache prefix reuse
            for prefix_text in sorted(layer.keys()):
                prior_sum = layer[prefix_text]
                lm_lp = scorer.score_logprob(prefix_text)
                scored_prefixes.append((lm_lp + prior_sum, prefix_text, prior_sum))
            scored_prefixes.sort(key=lambda x: x[0], reverse=True)
            surviving = [(p, pr) for _, p, pr in scored_prefixes[: config.beam_width]]
        else:
            surviving = list(layer.items())

        tier = tiers.get(pos, 0)
        transitions = _options_for_slot(slots[pos], tier, config)

        for prefix_text, prior_sum in surviving:
            for piece, step_len, prior_delta in transitions:
                next_pos = pos + step_len
                if next_pos > L:
                    continue
                next_text = prefix_text + piece
                next_prior = prior_sum + prior_delta
                next_layer = beams.setdefault(next_pos, {})
                prev_best_prior = next_layer.get(next_text)
                if prev_best_prior is None or next_prior > prev_best_prior:
                    next_layer[next_text] = next_prior

    final_layer = beams.get(L, {})
    # Always guarantee the untouched libchewing default is in the final comparison pool
    if default_text not in final_layer:
        final_layer[default_text] = 0.0

    # Score all final full-sentence candidates (sorted lexicographically to maximize KV prefix sharing!)
    scored_final: list[tuple[float, float, float, str]] = []
    for full_text in sorted(final_layer.keys()):
        prior_sum = final_layer[full_text]
        lm_lp = (
            base_score.total_logprob
            if full_text == default_text
            else scorer.score_logprob(full_text)
        )
        scored_final.append((lm_lp + prior_sum, lm_lp, prior_sum, full_text))

    scored_final.sort(key=lambda x: x[0], reverse=True)
    top_slice = scored_final[: max(config.top_n, 1)]
    probs = softmax_scores([x[0] for x in top_slice], temperature=config.temperature)

    ranked = [
        RankedCandidate(
            text=text,
            score=total_s,
            lm_logprob=lm_lp,
            prior_score=prior_s,
            prob=prob,
        )
        for (total_s, lm_lp, prior_s, text), prob in zip(top_slice, probs)
    ]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BeamDecodeResult(
        default_text=default_text,
        best_text=ranked[0].text if ranked else default_text,
        candidates=ranked,
        expanded_tiers=tiers,
        elapsed_ms=elapsed_ms,
        lm_eval_count=getattr(scorer, "score_calls", 0) - before_calls,
    )
