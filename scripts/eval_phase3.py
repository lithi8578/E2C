"""Phase 3 benchmark: compare Baseline vs 3A / 3B / 3C / 3D (zero-cost logit probe Top-3)."""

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
    EXP_3D_LOGIT_PROBE_TOP3,
    BeamConfig,
    rerank_decode_result,
)
from e2c.chewing_engine import ChewingEngine, DecodeResult
from e2c.lm_scorer import LlamaCppScorer
from e2c.metrics import count_char_matches, sentences_equivalent

PRESET_MAP: dict[str, BeamConfig] = {
    "3a": EXP_3A_CHAR_ONLY,
    "3b": EXP_3B_PHRASE_SPREAD,
    "3c": EXP_3C_WITH_PRIOR,
    "3d": EXP_3D_LOGIT_PROBE_TOP3,
}


def run_experiment(
    config: BeamConfig,
    samples: list[dict],
    decoded_cache: list[DecodeResult],
    scorer: LlamaCppScorer,
) -> dict:
    exact_sents = 0
    equiv_sents = 0
    total_chars = 0
    correct_chars = 0
    equiv_correct_chars = 0
    latencies_ms: list[float] = []
    eval_counts: list[int] = []
    rescued: list[dict] = []
    broken: list[dict] = []
    still_wrong: list[dict] = []
    top3_hit_sents = 0
    top3_equiv_sents = 0

    for idx, (sample, dec) in enumerate(zip(samples, decoded_cache), start=1):
        scorer.clear_cache()
        gold = str(sample["text"])
        base_pred = dec.default_text

        res = rerank_decode_result(dec, scorer, config)
        pred = res.best_text

        latencies_ms.append(res.elapsed_ms)
        eval_counts.append(res.lm_eval_count)
        if idx % 25 == 0 or idx == len(samples):
            print(
                f"    進度 {idx}/{len(samples)} | 平均 {statistics.mean(latencies_ms):.1f} ms/句",
                flush=True,
            )

        matched, total = count_char_matches(pred, gold, ignore_pronouns=False)
        eq_matched, _ = count_char_matches(pred, gold, ignore_pronouns=True)
        correct_chars += matched
        equiv_correct_chars += eq_matched
        total_chars += total

        is_exact = pred == gold
        is_equiv = sentences_equivalent(pred, gold, ignore_pronouns=True)
        if is_exact:
            exact_sents += 1
        if is_equiv:
            equiv_sents += 1
        if any(c.text == gold for c in res.candidates[:3]):
            top3_hit_sents += 1
        if any(sentences_equivalent(c.text, gold, ignore_pronouns=True) for c in res.candidates[:3]):
            top3_equiv_sents += 1

        base_ok = sentences_equivalent(base_pred, gold, ignore_pronouns=True)
        if not base_ok and is_equiv:
            rescued.append(
                {
                    "id": sample["id"],
                    "gold": gold,
                    "baseline": base_pred,
                    "pred": pred,
                    "top3": [(c.text, round(c.prob, 3)) for c in res.candidates[:3]],
                    "ms": round(res.elapsed_ms, 1),
                    "evals": res.lm_eval_count,
                }
            )
        elif base_ok and not is_equiv:
            broken.append(
                {
                    "id": sample["id"],
                    "gold": gold,
                    "pred": pred,
                    "top3": [(c.text, round(c.prob, 3)) for c in res.candidates[:3]],
                }
            )
        elif not is_equiv:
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
        "equiv_sentences": equiv_sents,
        "equiv_sentence_accuracy": equiv_sents / n if n else 0.0,
        "top3_sentence_accuracy": top3_hit_sents / n if n else 0.0,
        "top3_equiv_sentence_accuracy": top3_equiv_sents / n if n else 0.0,
        "correct_chars": correct_chars,
        "equiv_correct_chars": equiv_correct_chars,
        "total_chars": total_chars,
        "char_accuracy": correct_chars / total_chars if total_chars else 0.0,
        "equiv_char_accuracy": equiv_correct_chars / total_chars if total_chars else 0.0,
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
        description="Run Phase 3 Beam Search comparison experiments (3A / 3B / 3C / 3D)."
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
        choices=["3a", "3b", "3c", "3d"],
        default=["3d", "3c"],
        help="Which preset experiments to run (default: 3d 3c)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of sentences (0 = all)",
    )
    parser.add_argument(
        "--probe-delta",
        type=float,
        default=None,
        help="Override 3D logit-probe delta threshold (default: -0.5)",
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
        help="Override beam width K",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="台灣繁體中文：\n",
        help="Context prefix passed to LM scorer (default: '台灣繁體中文：\\n')",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for llama.cpp",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="Number of layers to offload to GPU (0 = CPU only, -1 = full GPU e.g. Colab T4)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output JSON report path",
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
    base_equiv = 0
    base_correct_chars = 0
    base_equiv_chars = 0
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
            if sentences_equivalent(dec.default_text, gold, ignore_pronouns=True):
                base_equiv += 1
            m, tot = count_char_matches(dec.default_text, gold, ignore_pronouns=False)
            eq_m, _ = count_char_matches(dec.default_text, gold, ignore_pronouns=True)
            base_correct_chars += m
            base_equiv_chars += eq_m
            base_total_chars += tot

    n = len(samples)
    baseline_summary = {
        "total_sentences": n,
        "exact_sentences": base_exact,
        "sentence_accuracy": base_exact / n if n else 0.0,
        "equiv_sentences": base_equiv,
        "equiv_sentence_accuracy": base_equiv / n if n else 0.0,
        "correct_chars": base_correct_chars,
        "equiv_correct_chars": base_equiv_chars,
        "total_chars": base_total_chars,
        "char_accuracy": base_correct_chars / base_total_chars if base_total_chars else 0.0,
        "equiv_char_accuracy": base_equiv_chars / base_total_chars if base_total_chars else 0.0,
        "avg_latency_ms": statistics.mean(chewing_ms) if chewing_ms else 0.0,
    }

    # Step 2: Load LM scorer once and run each experiment preset
    scorer = LlamaCppScorer(
        args.model,
        n_threads=args.threads,
        n_gpu_layers=args.gpu_layers,
        prefix=args.prefix,
    )
    print(
        f"模型載入耗時：{scorer.load_time_ms:.1f} ms | gpu_layers={args.gpu_layers} | "
        f"prefix={args.prefix!r} | 測試句數={n}"
    )
    print("=" * 104)

    exp_results: dict[str, dict] = {}
    for key in args.experiments:
        cfg = PRESET_MAP[key]
        if args.probe_delta is not None:
            cfg = replace(cfg, probe_delta_threshold=args.probe_delta)
        if args.t_low is not None:
            cfg = replace(cfg, t_low=args.t_low)
        if args.t_high is not None:
            cfg = replace(cfg, t_high=args.t_high)
        if args.beam_width is not None:
            cfg = replace(cfg, beam_width=args.beam_width)

        print(f"正在執行 {cfg.name} (mode={cfg.detection_mode}, K={cfg.beam_width}) ...")
        exp_results[cfg.name] = run_experiment(cfg, samples, decoded_cache, scorer)

    # Step 3: Print clean side-by-side summary table
    print("\n" + "=" * 104)
    print("Phase 3 對照實驗成績表（括號內為忽略 他/她、你/妳）")
    print("=" * 104)
    header = (
        f"{'實驗組':<23} | {'整句全對(忽略他她)':<18} | {'Top-3含正解':<11} | "
        f"{'逐字(忽略他她)':<15} | {'救回/改壞':<9} | {'平均耗時':<9} | {'LM呼叫'}"
    )
    print(header)
    print("-" * 104)
    print(
        f"{'Baseline (libchewing)':<23} | "
        f"{baseline_summary['sentence_accuracy']*100:5.1f}% ({baseline_summary['equiv_sentence_accuracy']*100:5.1f}%)    | "
        f"{'-':<11} | "
        f"{baseline_summary['char_accuracy']*100:5.2f}% ({baseline_summary['equiv_char_accuracy']*100:5.2f}%) | "
        f"{'-':<9} | "
        f"{baseline_summary['avg_latency_ms']:6.1f} ms | -"
    )
    for name, r in exp_results.items():
        print(
            f"{name:<23} | "
            f"{r['sentence_accuracy']*100:5.1f}% ({r['equiv_sentence_accuracy']*100:5.1f}%)    | "
            f"{r['top3_equiv_sentence_accuracy']*100:5.1f}%      | "
            f"{r['char_accuracy']*100:5.2f}% ({r['equiv_char_accuracy']*100:5.2f}%) | "
            f"+{r['rescued_count']:2d} / -{r['broken_count']:2d} | "
            f"{r['avg_latency_ms']:6.1f} ms | {r['avg_lm_evals']:5.1f}"
        )

    best_name = max(
        exp_results.keys(),
        key=lambda k: (exp_results[k]["equiv_sentence_accuracy"], exp_results[k]["equiv_char_accuracy"]),
    )
    best = exp_results[best_name]
    print(f"\n--- 最佳實驗組 [{best_name}] 細節 ---")
    if best["rescued"]:
        print(f"成功救回 ({len(best['rescued'])} 句，顯示前 10 句):")
        for item in best["rescued"][:10]:
            print(f"  [{item['id']}] {item['baseline']}  ==>  {item['pred']} ({item['ms']} ms, {item['evals']} evals)")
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
            "gpu_layers": args.gpu_layers,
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
