"""Phase 4 multi-model benchmark runner (supports both local CPU and Google Colab T4 GPU).

Usage (e.g. on Google Colab T4 with CUDA llama-cpp-python):
    python3 scripts/eval_phase4_models.py \
      -d data/dev.jsonl \
      --gpu-layers -1 \
      --models models/qwen2.5-0.5b-instruct-q4_k_m.gguf models/qwen3-0.6b-q4_k_m.gguf \
      --report results/phase4_dev_leaderboard.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.beam_decoder import EXP_3C_WITH_PRIOR, EXP_3D_LOGIT_PROBE_TOP3
from e2c.chewing_engine import ChewingEngine, DecodeResult
from e2c.lm_scorer import LlamaCppScorer
from e2c.metrics import count_char_matches, sentences_equivalent
from scripts.eval_phase3 import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4 multi-model leaderboard on a dev/test JSONL dataset."
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        required=True,
        help="Path to dev.jsonl (or test.jsonl for final evaluation)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        required=True,
        help="List of GGUF model files to benchmark",
    )
    parser.add_argument(
        "--strategy",
        choices=["3d", "3c"],
        default="3d",
        help="Decoding strategy (default: 3d zero-cost logit probe Top-3)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="台灣繁體中文：\n",
        help="Context prefix passed to each LM",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="GPU layers (0 = CPU, -1 = full GPU e.g. Colab T4)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for llama.cpp",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on sentences (0 = all)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON output report path",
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

    # Decode libchewing once for all models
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
    baseline = {
        "name": "Baseline (libchewing)",
        "size_mb": 0.0,
        "load_ms": 0.0,
        "sentence_accuracy": base_exact / n if n else 0.0,
        "equiv_sentence_accuracy": base_equiv / n if n else 0.0,
        "char_accuracy": base_correct_chars / base_total_chars if base_total_chars else 0.0,
        "equiv_char_accuracy": base_equiv_chars / base_total_chars if base_total_chars else 0.0,
        "avg_latency_ms": statistics.mean(chewing_ms) if chewing_ms else 0.0,
        "p95_latency_ms": 0.0,
        "avg_lm_evals": 0.0,
    }

    cfg = EXP_3D_LOGIT_PROBE_TOP3 if args.strategy == "3d" else EXP_3C_WITH_PRIOR
    leaderboard: list[dict] = []

    for model_path in args.models:
        if not model_path.exists():
            print(f"[跳過] 找不到模型：{model_path}", file=sys.stderr)
            continue

        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"\n>>> 評測模型：{model_path.name} ({size_mb:.1f} MB) ...")
        scorer = LlamaCppScorer(
            str(model_path),
            n_threads=args.threads,
            n_gpu_layers=args.gpu_layers,
            prefix=args.prefix,
        )
        res = run_experiment(replace(cfg), samples, decoded_cache, scorer)
        leaderboard.append(
            {
                "name": model_path.name,
                "model_path": str(model_path),
                "size_mb": round(size_mb, 1),
                "load_ms": round(scorer.load_time_ms, 1),
                "sentence_accuracy": res["sentence_accuracy"],
                "equiv_sentence_accuracy": res["equiv_sentence_accuracy"],
                "top3_equiv_sentence_accuracy": res["top3_equiv_sentence_accuracy"],
                "char_accuracy": res["char_accuracy"],
                "equiv_char_accuracy": res["equiv_char_accuracy"],
                "rescued_count": res["rescued_count"],
                "broken_count": res["broken_count"],
                "avg_latency_ms": res["avg_latency_ms"],
                "p95_latency_ms": res["p95_latency_ms"],
                "avg_lm_evals": res["avg_lm_evals"],
                "details": res,
            }
        )
        del scorer
        gc.collect()

    print("\n" + "=" * 112)
    print(f"Phase 4 多模型評比總表（資料集：{args.dataset.name}，共 {n} 句，策略：{cfg.name}，gpu_layers={args.gpu_layers}）")
    print("=" * 112)
    print(
        f"| {'模型':<34} | {'體積':>7} | {'整句(忽略他她)':>15} | "
        f"{'逐字(忽略他她)':>15} | {'救/壞':>7} | {'平均ms':>7} | {'P95 ms':>7} | {'呼叫':>5} |"
    )
    print("|" + "-" * 36 + "|" + "-" * 9 + "|" + "-" * 17 + "|" + "-" * 17 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 7 + "|")
    print(
        f"| {baseline['name']:<34} | {'~5 MB':>7} | "
        f"{baseline['sentence_accuracy']*100:5.1f}% ({baseline['equiv_sentence_accuracy']*100:5.1f}%) | "
        f"{baseline['char_accuracy']*100:5.2f}% ({baseline['equiv_char_accuracy']*100:5.2f}%) | "
        f"{'-':>7} | {baseline['avg_latency_ms']:7.1f} | {'-':>7} | {'-':>5} |"
    )
    for row in sorted(leaderboard, key=lambda r: (r["equiv_sentence_accuracy"], r["equiv_char_accuracy"]), reverse=True):
        print(
            f"| {row['name'][:34]:<34} | {row['size_mb']:5.0f}MB | "
            f"{row['sentence_accuracy']*100:5.1f}% ({row['equiv_sentence_accuracy']*100:5.1f}%) | "
            f"{row['char_accuracy']*100:5.2f}% ({row['equiv_char_accuracy']*100:5.2f}%) | "
            f"+{row['rescued_count']:2d}/-{row['broken_count']:2d} | "
            f"{row['avg_latency_ms']:7.1f} | {row['p95_latency_ms']:7.1f} | {row['avg_lm_evals']:5.1f} |"
        )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": str(args.dataset),
            "strategy": cfg.name,
            "prefix": args.prefix,
            "gpu_layers": args.gpu_layers,
            "baseline": baseline,
            "models": [{k: v for k, v in r.items() if k != "details"} for r in leaderboard],
            "full_details": {r["name"]: r["details"] for r in leaderboard},
        }
        args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整報告已存至：{args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
