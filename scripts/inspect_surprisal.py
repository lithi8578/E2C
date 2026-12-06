"""Phase 2 inspector: measure LM latency, gold-vs-pred win rate, and wrong-char surprisal separation."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.lm_scorer import LlamaCppScorer, softmax_scores


def _inspect_baseline_errors(
    scorer: LlamaCppScorer,
    baseline_path: Path,
    *,
    limit: int,
    temperature: float,
    output_path: Path | None,
) -> None:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    sentence_errors = data.get("sentence_errors", [])
    if limit > 0:
        sentence_errors = sentence_errors[:limit]

    if not sentence_errors:
        print("Baseline 報告中沒有錯誤句子可分析。")
        return

    gold_wins = 0
    latencies_ms: list[float] = []
    correct_char_surprisals: list[float] = []
    wrong_char_surprisals: list[float] = []
    wrong_span_surprisals: list[float] = []
    correct_span_surprisals: list[float] = []
    details: list[dict] = []

    print("=" * 72)
    print(f"Phase 2 Surprisal 與裁判能力檢驗（模型載入耗時：{scorer.load_time_ms:.1f} ms）")
    print("=" * 72)

    for item in sentence_errors:
        sid = item["id"]
        gold = item["gold"]
        pred = item["pred"]

        s_pred = scorer.score_sentence(pred, align_chars=True)
        s_gold = scorer.score_sentence(gold, align_chars=False)
        latencies_ms.append(s_pred.elapsed_ms)

        probs = softmax_scores(
            [s_gold.total_logprob, s_pred.total_logprob], temperature=temperature
        )
        win = s_gold.total_logprob > s_pred.total_logprob
        if win:
            gold_wins += 1

        verdict = "WIN " if win else "LOSS"
        print(
            f"\n[{sid}] {verdict} | gold={s_gold.total_logprob:7.2f} ({probs[0]*100:4.1f}%) "
            f"vs pred={s_pred.total_logprob:7.2f} ({probs[1]*100:4.1f}%) | {s_pred.elapsed_ms:.1f} ms"
        )
        print(f"  正解: {gold}")
        print(f"  預測: {pred}")

        # Show per-character surprisal on `pred`
        char_rows: list[dict] = []
        same_len = len(pred) == len(gold)
        line_parts: list[str] = []
        for cs in s_pred.chars:
            is_wrong = same_len and (pred[cs.char_index] != gold[cs.char_index])
            if same_len:
                if is_wrong:
                    wrong_char_surprisals.append(cs.surprisal)
                    wrong_span_surprisals.append(cs.span_surprisal)
                else:
                    correct_char_surprisals.append(cs.surprisal)
                    correct_span_surprisals.append(cs.span_surprisal)

            mark = "*" if is_wrong else " "
            merged_tag = "~" if cs.is_merged_token else ""
            line_parts.append(f"{mark}{cs.char}{merged_tag}:{cs.surprisal:.1f}")
            char_rows.append(
                {
                    "idx": cs.char_index,
                    "char": cs.char,
                    "gold_char": gold[cs.char_index] if same_len else None,
                    "is_wrong": is_wrong,
                    "surprisal": round(cs.surprisal, 4),
                    "span_surprisal": round(cs.span_surprisal, 4),
                    "is_merged_token": cs.is_merged_token,
                    "token_char_span": list(cs.token_char_span),
                }
            )

        print("  逐字 surprisal (*=錯字, ~=合併詞token):")
        print("   ", " ".join(line_parts))

        details.append(
            {
                "id": sid,
                "category": item.get("category"),
                "gold": gold,
                "pred": pred,
                "gold_logprob": round(s_gold.total_logprob, 4),
                "pred_logprob": round(s_pred.total_logprob, 4),
                "gold_wins": win,
                "pred_elapsed_ms": round(s_pred.elapsed_ms, 2),
                "chars": char_rows,
            }
        )

    total = len(sentence_errors)
    print("\n" + "=" * 72)
    print("Phase 2 總結統計")
    print("=" * 72)
    print(f"裁判勝率 (logP(正解) > logP(錯句)): {gold_wins}/{total} ({gold_wins/total*100:.1f}%)")
    print(
        f"單句評分耗時 (CPU): 平均 {statistics.mean(latencies_ms):.1f} ms | "
        f"中位數 {statistics.median(latencies_ms):.1f} ms"
    )

    threshold_table: list[dict] = []
    if correct_char_surprisals and wrong_char_surprisals:
        print(
            f"正確字 surprisal: 平均 {statistics.mean(correct_char_surprisals):.2f} | "
            f"中位數 {statistics.median(correct_char_surprisals):.2f}"
        )
        print(
            f"錯誤字 surprisal: 平均 {statistics.mean(wrong_char_surprisals):.2f} | "
            f"中位數 {statistics.median(wrong_char_surprisals):.2f}"
        )
        print("\n--- 門檻試算（用 span_surprisal 判斷可疑位置，可幫 Phase 3 定門檻） ---")
        print(f"{'門檻 (>=)':<10} | {'抓到錯字比例 (Recall)':<22} | {'誤觸正確字比例 (FP)':<20}")
        for th in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0):
            recall = sum(1 for x in wrong_span_surprisals if x >= th) / len(wrong_span_surprisals)
            fp = sum(1 for x in correct_span_surprisals if x >= th) / len(correct_span_surprisals)
            print(f"{th:<10.1f} | {recall*100:6.1f}%                | {fp*100:6.1f}%")
            threshold_table.append(
                {
                    "threshold": th,
                    "wrong_recall": round(recall, 4),
                    "correct_false_positive": round(fp, 4),
                }
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_obj = {
            "model_path": scorer.model_path,
            "prefix": scorer.prefix,
            "load_time_ms": round(scorer.load_time_ms, 2),
            "sentences_tested": total,
            "gold_wins": gold_wins,
            "gold_win_rate": round(gold_wins / total, 4),
            "avg_latency_ms": round(statistics.mean(latencies_ms), 2),
            "median_latency_ms": round(statistics.median(latencies_ms), 2),
            "correct_char_surprisal_mean": (
                round(statistics.mean(correct_char_surprisals), 4)
                if correct_char_surprisals
                else None
            ),
            "wrong_char_surprisal_mean": (
                round(statistics.mean(wrong_char_surprisals), 4)
                if wrong_char_surprisals
                else None
            ),
            "threshold_scan": threshold_table,
            "details": details,
        }
        output_path.write_text(
            json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n完整報告已存至：{output_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2 LM scorer verification and surprisal inspector."
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Path to GGUF model file (e.g., models/qwen2.5-0.5b-instruct-q4_k_m.gguf)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "results" / "baseline_custom.json",
        help="Phase 1 baseline JSON report to inspect (default: results/baseline_custom.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Max number of error sentences to inspect (0 = all, default: 30)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for llama.cpp (default: min(cpu_count, 6))",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="\n",
        help="Leading context prefix before each scored sentence (default: newline)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=2.5,
        help="Softmax temperature for display probabilities (default: 2.5)",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Quickly compare 2+ arbitrary candidate sentences instead of inspecting baseline",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to save JSON inspection report (e.g., results/phase2_surprisal.json)",
    )
    args = parser.parse_args(argv)

    scorer = LlamaCppScorer(
        args.model,
        n_threads=args.threads,
        prefix=args.prefix,
    )

    if args.compare:
        rows = scorer.compare_candidates(args.compare, temperature=args.temperature)
        print(f"模型載入耗時：{scorer.load_time_ms:.1f} ms")
        for text, lp, prob, ms in rows:
            print(f"  {prob*100:5.1f}% | logP={lp:8.2f} | {ms:5.1f} ms | {text}")
        return 0

    if not args.baseline.exists():
        raise SystemExit(f"Baseline report not found: {args.baseline}")

    _inspect_baseline_errors(
        scorer,
        args.baseline,
        limit=args.limit,
        temperature=args.temperature,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
