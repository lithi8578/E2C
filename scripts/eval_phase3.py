"""Phase 3 benchmark: compare Baseline vs Exp 3A (char) vs Exp 3B (phrase+spread) vs Exp 3C (+prior)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.beam_decoder import (
    EXP_3A_CHAR_ONLY,
    EXP_3B_PHRASE_SPREAD,
    EXP_3C_WITH_PRIOR,
    BeamConfig,
    rerank_decode_result,
)
from e2c.chewing_engine import ChewingEngine, DecodeResult
from e2c.lm_scorer import LlamaCppScorer

PRESET_MAP: dict[str, BeamConfig] = {
    "3a": EXP_3A_CHAR_ONLY,
    "3b": EXP_3B_PHRASE_SPREAD,
    "3c": EXP_3C_WITH_PRIOR,
}


def _char_matches(pred: str, gold: str) -> tuple[int, int]:
    """Return `(matched_chars, total_gold_chars)`."""
    n = len(gold)
    m = min(len(pred), n)
    matched = sum(1 for a, b in zip(pred[:m], gold[:m]) if a == b)
    return matched, n


def _run_experiment(
    config: BeamConfig,
    samples: list[dict],
    decoded_cache: list[DecodeResult],
    scorer: LlamaCppScorer,
) -> dict:
    exact_sents = 0
    total_chars = 0
    correct_chars = 0
    latencies_ms: list[float] = []
    eval_counts: list[int] = []
    rescued: list[dict] = []
    broken: list[dict] = []
    still_wrong: list[dict] = []
    top3_hit_sents = 0

    for sample, dec in zip(samples, decoded_cache):
        scorer.clear_cache()
        gold = str(sample["text"])
        base_pred = dec.default_text

        res = rerank_decode_result(dec, scorer, config)
        pred = res.best_text

        latencies_ms.append(res.elapsed_ms)
        eval_counts.append(res.lm_eval_count)

        matched, total = _char_matches(pred, gold)
        correct_chars += matched
        total_chars += total

        is_exact = pred == gold
        if is_exact:
            exact_sents += 1
        if any(c.text == gold for c in res.candidates[:3]):
            top3_hit_sents += 1

        base_ok = base_pred == gold
        if not base_ok and is_exact:
            rescued.append(
                {
                    "id": sample["id"],
                    "gold": gold,
                    "baseline": base_pred,
                    "pred": pred,
                    "top3": [(c.text, round(c.prob, 3)) for c in res.candidates[:3]],
                    "ms": round(res.elapsed_ms, 1),
                }
            )
        elif base_ok and not is_exact:
            broken.append(
                {
                    "id": sample["id"],
                    "gold": gold,
                    "pred": pred,
                    "top3": [(c.text, round(c.prob, 3)) for c in res.candidates[:3]],
                }
            )
        elif not is_exact:
            still_wrong.append(
                {
                    "id": sample["id"],
                    "gold": gold,
                    "baseline": base_pred,
                    "pred": pred,
                    "top3": [(c.text, round(c.prob, 3)) for c in res.candidates[:3]],
                }
            )

    n = len(samples)
    sorted_lat = sorted(latencies_ms)
    p95_idx = max(0, int(len(sorted_lat) * 0.95) - 1) if sorted_lat else 0

    return {
        "config": asdict(config),
        "total_sentences": n,
        "exact_sentences": exact_sents,
        "sentence_accuracy": exact_sents / n if n else 0.0,
        "top3_sentence_accuracy": top3_hit_sents / n if n else 0.0,
        "correct_chars": correct_chars,
        "total_chars": total_chars,
        "char_accuracy": correct_chars / total_chars if total_chars else 0.0,
        "rescued_count": len(rescued),
        "broken_count": len(broken),
        "avg_latency_ms": statistics.mean(latencies_ms) if latencies_ms else 0.0,
        "p95_latency_ms": sorted_lat[p95_idx] if sorted_lat else 0.0,
        "avg_lm_evals": statistics.mean(eval_counts) if eval_counts else 0.0,
        "rescued": rescued,
        "broken": broken,
        "still_wrong": still_wrong,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Beam Search comparison experiments (3A / 3B / 3C)."
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Path to GGUF model file",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        default=ROOT / "data" / "eval.jsonl",
        help="Evaluation JSONL dataset (default: data/eval.jsonl)",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["3a", "3b", "3c"],
        default=["3a", "3b", "3c"],
        help="Which preset experiments to run (default: 3a 3b 3c)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of sentences (0 = all)",
    )
    parser.add_argument(
        "--t-low",
        type=float,
        default=None,
        help="Override Tier-1 surprisal threshold (default: 5.5)",
    )
    parser.add_argument(
        "--t-high",
        type=float,
        default=None,
        help="Override Tier-2 surprisal threshold (default: 9.0)",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=None,
        help="Override beam width K (default: 6)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="\n",
        help="Context prefix passed to LM scorer (try e.g. '台灣繁體中文：\\n')",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for llama.cpp",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output JSON report path (e.g., results/phase3_custom_qwen05b.json)",
    )
    args = parser.parse_args(argv)

    if not args.dataset.exists():
        raise SystemExit(f"Dataset not found: {args.dataset}")

    samples: list[dict] = []
    with args.dataset.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if args.limit > 0:
        samples = samples[: args.limit]

    # Step 1: Run libchewing once for all sentences and compute Baseline metrics
    base_exact = 0
    base_correct_chars = 0
    base_total_chars = 0
    chewing_ms: list[float] = []
    decoded_cache: list[DecodeResult] = []

    with ChewingEngine() as engine:
        for sample in samples:
            t0 = time.perf_counter()
            dec = engine.decode_line(sample["keys"], with_candidates=True, max_candidates=25)
            chewing_ms.append((time.perf_counter() - t0) * 1000.0)
            decoded_cache.append(dec)

            gold = str(sample["text"])
            if dec.default_text == gold:
                base_exact += 1
            m, tot = _char_matches(dec.default_text, gold)
            base_correct_chars += m
            base_total_chars += tot

    baseline_summary = {
        "total_sentences": len(samples),
        "exact_sentences": base_exact,
        "sentence_accuracy": base_exact / len(samples) if samples else 0.0,
        "correct_chars": base_correct_chars,
        "total_chars": base_total_chars,
        "char_accuracy": base_correct_chars / base_total_chars if base_total_chars else 0.0,
        "avg_latency_ms": statistics.mean(chewing_ms) if chewing_ms else 0.0,
    }

    # Step 2: Load LM scorer once and run each experiment preset
    scorer = LlamaCppScorer(args.model, n_threads=args.threads, prefix=args.prefix)
    print(f"模型載入耗時：{scorer.load_time_ms:.1f} ms | prefix={args.prefix!r} | 測試句數={len(samples)}")
    print("=" * 92)

    exp_results: dict[str, dict] = {}
    for key in args.experiments:
        cfg = PRESET_MAP[key]
        if args.t_low is not None:
            cfg = replace(cfg, t_low=args.t_low)
        if args.t_high is not None:
            cfg = replace(cfg, t_high=args.t_high)
        if args.beam_width is not None:
            cfg = replace(cfg, beam_width=args.beam_width)

        print(f"正在執行 {cfg.name} (t_low={cfg.t_low}, t_high={cfg.t_high}, K={cfg.beam_width}) ...")
        exp_results[cfg.name] = _run_experiment(cfg, samples, decoded_cache, scorer)

    # Step 3: Print clean side-by-side summary table
    print("\n" + "=" * 92)
    print("Phase 3 對照實驗成績表")
    print("=" * 92)
    header = (
        f"{'實驗組':<22} | {'整句全對':<14} | {'Top-3含正解':<11} | "
        f"{'逐字正確率':<10} | {'救回/改壞':<9} | {'平均耗時':<9} | {'LM呼叫'}"
    )
    print(header)
    print("-" * 92)
    print(
        f"{'Baseline (libchewing)':<22} | "
        f"{baseline_summary['sentence_accuracy']*100:5.1f}% ({baseline_summary['exact_sentences']:2d}/{len(samples):2d}) | "
        f"{'-':<11} | "
        f"{baseline_summary['char_accuracy']*100:6.2f}%    | "
        f"{'-':<9} | "
        f"{baseline_summary['avg_latency_ms']:6.1f} ms | -"
    )
    for name, r in exp_results.items():
        print(
            f"{name:<22} | "
            f"{r['sentence_accuracy']*100:5.1f}% ({r['exact_sentences']:2d}/{len(samples):2d}) | "
            f"{r['top3_sentence_accuracy']*100:5.1f}%      | "
            f"{r['char_accuracy']*100:6.2f}%    | "
            f"+{r['rescued_count']:2d} / -{r['broken_count']:2d} | "
            f"{r['avg_latency_ms']:6.1f} ms | {r['avg_lm_evals']:5.1f}"
        )

    # Print rescued / broken / remaining errors for the last (best) experiment
    best_name = max(exp_results.keys(), key=lambda k: (exp_results[k]["sentence_accuracy"], exp_results[k]["char_accuracy"]))
    best = exp_results[best_name]
    print(f"\n--- 最佳實驗組 [{best_name}] 細節 ---")
    if best["rescued"]:
        print(f"成功救回 ({len(best['rescued'])} 句):")
        for item in best["rescued"][:10]:
            print(f"  [{item['id']}] {item['baseline']}  ==>  {item['pred']} ({item['ms']} ms)")
    if best["broken"]:
        print(f"\n不慎改壞 ({len(best['broken'])} 句):")
        for item in best["broken"][:10]:
            print(f"  [{item['id']}] 原對: {item['gold']}  ==>  改錯: {item['pred']} | top3={item['top3']}")
    if best["still_wrong"]:
        print(f"\n仍未全對 ({len(best['still_wrong'])} 句，顯示前 8 句):")
        for item in best["still_wrong"][:8]:
            print(f"  [{item['id']}] 正解: {item['gold']} | 輸出: {item['pred']} | top3={item['top3']}")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_path": args.model,
            "prefix": args.prefix,
            "dataset": str(args.dataset),
            "load_time_ms": round(scorer.load_time_ms, 2),
            "kv_prefix_reused_tokens": scorer.kv_prefix_reused_tokens,
            "baseline": baseline_summary,
            "experiments": exp_results,
        }
        args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整實驗報告已存至：{args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
