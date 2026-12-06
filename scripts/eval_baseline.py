"""Phase 1 baseline evaluator: measure pure libchewing accuracy, latency, and error rank distribution."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.chewing_engine import ChewingEngine, ChunkResult
from e2c.metrics import chars_equivalent, count_char_matches, sentences_equivalent
from e2c.parser import Segment


@dataclass
class CharErrorDetail:
    sample_id: str
    category: str
    pos_in_sentence: int
    pred_char: str
    gold_char: str
    zhuyin: str
    char_rank: int | None
    phrase_match: str | None
    phrase_rank: int | None
    best_rank: int | None
    top5_phrases: list[str]
    top10_chars: list[str]


def _best_rank(char_rank: int | None, phrase_rank: int | None) -> int | None:
    ranks = [r for r in (char_rank, phrase_rank) if r is not None]
    return min(ranks) if ranks else None


def evaluate_dataset(
    engine: ChewingEngine,
    samples: list[dict],
    *,
    max_candidates: int = 30,
) -> dict:
    total_sents = 0
    exact_sents = 0
    equiv_sents = 0
    total_chars = 0
    correct_chars = 0
    equiv_correct_chars = 0
    pronoun_only_char_diffs = 0
    length_mismatch_sents = 0

    latencies_ms: list[float] = []
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "sents": 0,
            "exact_sents": 0,
            "equiv_sents": 0,
            "chars": 0,
            "correct_chars": 0,
            "equiv_correct_chars": 0,
        }
    )
    errors: list[CharErrorDetail] = []
    sentence_errors: list[dict] = []

    for sample in samples:
        sample_id = str(sample["id"])
        category = str(sample.get("category", "unknown"))
        gold_text = str(sample["text"])
        keys = str(sample["keys"])

        t0 = time.perf_counter()
        res = engine.decode_line(keys, with_candidates=True, max_candidates=max_candidates)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        pred_text = res.default_text
        total_sents += 1
        by_category[category]["sents"] += 1

        is_exact = pred_text == gold_text
        is_equiv = sentences_equivalent(pred_text, gold_text, ignore_pronouns=True)
        if is_exact:
            exact_sents += 1
            by_category[category]["exact_sents"] += 1
        if is_equiv:
            equiv_sents += 1
            by_category[category]["equiv_sents"] += 1
        if not is_exact:
            sentence_errors.append(
                {
                    "id": sample_id,
                    "category": category,
                    "keys": keys,
                    "gold": gold_text,
                    "pred": pred_text,
                    "pronoun_only_diff": is_equiv,
                }
            )

        if len(pred_text) != len(gold_text):
            length_mismatch_sents += 1
            matched, _ = count_char_matches(pred_text, gold_text, ignore_pronouns=False)
            eq_matched, _ = count_char_matches(pred_text, gold_text, ignore_pronouns=True)
            total_chars += len(gold_text)
            by_category[category]["chars"] += len(gold_text)
            correct_chars += matched
            equiv_correct_chars += eq_matched
            by_category[category]["correct_chars"] += matched
            by_category[category]["equiv_correct_chars"] += eq_matched
            continue

        # Walk segments aligned 1-to-1 with gold_text
        offset = 0
        for seg in res.segments:
            if isinstance(seg, Segment):
                seg_len = len(seg.text)
                offset += seg_len
                continue

            assert isinstance(seg, ChunkResult)
            chunk_len = len(seg.default_text)
            for p in seg.positions:
                sent_idx = offset + p.pos
                if sent_idx >= len(gold_text):
                    break
                gold_ch = gold_text[sent_idx]
                pred_ch = p.default_char
                total_chars += 1
                by_category[category]["chars"] += 1

                if pred_ch == gold_ch:
                    correct_chars += 1
                    equiv_correct_chars += 1
                    by_category[category]["correct_chars"] += 1
                    by_category[category]["equiv_correct_chars"] += 1
                    continue

                if chars_equivalent(pred_ch, gold_ch, ignore_pronouns=True):
                    equiv_correct_chars += 1
                    pronoun_only_char_diffs += 1
                    by_category[category]["equiv_correct_chars"] += 1
                    continue

                # Inspect candidate rank for this error
                char_rank = (
                    p.char_candidates.index(gold_ch) + 1
                    if gold_ch in p.char_candidates
                    else None
                )
                phrase_match: str | None = None
                phrase_rank: int | None = None
                for idx, phrase in enumerate(p.phrase_candidates, start=1):
                    end_idx = sent_idx + len(phrase)
                    if end_idx <= len(gold_text) and gold_text[sent_idx:end_idx] == phrase:
                        phrase_match = phrase
                        phrase_rank = idx
                        break

                errors.append(
                    CharErrorDetail(
                        sample_id=sample_id,
                        category=category,
                        pos_in_sentence=sent_idx,
                        pred_char=pred_ch,
                        gold_char=gold_ch,
                        zhuyin=p.syllable.zhuyin,
                        char_rank=char_rank,
                        phrase_match=phrase_match,
                        phrase_rank=phrase_rank,
                        best_rank=_best_rank(char_rank, phrase_rank),
                        top5_phrases=p.phrase_candidates[:5],
                        top10_chars=p.char_candidates[:10],
                    )
                )
            offset += chunk_len

    # Rank bucket distribution (validates user's 3-tier intuition)
    rank_buckets = {
        "rank_1_to_3": 0,
        "rank_4_to_20": 0,
        "rank_over_20_or_missing": 0,
    }
    for err in errors:
        if err.best_rank is not None and err.best_rank <= 3:
            rank_buckets["rank_1_to_3"] += 1
        elif err.best_rank is not None and err.best_rank <= 20:
            rank_buckets["rank_4_to_20"] += 1
        else:
            rank_buckets["rank_over_20_or_missing"] += 1

    sorted_lat = sorted(latencies_ms)
    p95_idx = max(0, int(len(sorted_lat) * 0.95) - 1) if sorted_lat else 0

    return {
        "summary": {
            "total_sentences": total_sents,
            "exact_sentences": exact_sents,
            "sentence_accuracy": exact_sents / total_sents if total_sents else 0.0,
            "equiv_sentences": equiv_sents,
            "equiv_sentence_accuracy": equiv_sents / total_sents if total_sents else 0.0,
            "total_zhuyin_chars": total_chars,
            "correct_zhuyin_chars": correct_chars,
            "char_accuracy": correct_chars / total_chars if total_chars else 0.0,
            "equiv_correct_zhuyin_chars": equiv_correct_chars,
            "equiv_char_accuracy": equiv_correct_chars / total_chars if total_chars else 0.0,
            "pronoun_only_char_diffs": pronoun_only_char_diffs,
            "length_mismatch_sentences": length_mismatch_sents,
            "avg_latency_ms": statistics.mean(latencies_ms) if latencies_ms else 0.0,
            "p95_latency_ms": sorted_lat[p95_idx] if sorted_lat else 0.0,
            "error_count": len(errors),
            "rank_buckets": rank_buckets,
            "oracle_char_acc_top3": (
                (equiv_correct_chars + rank_buckets["rank_1_to_3"]) / total_chars
                if total_chars
                else 0.0
            ),
            "oracle_char_acc_top20": (
                (
                    equiv_correct_chars
                    + rank_buckets["rank_1_to_3"]
                    + rank_buckets["rank_4_to_20"]
                )
                / total_chars
                if total_chars
                else 0.0
            ),
        },
        "by_category": dict(by_category),
        "sentence_errors": sentence_errors,
        "char_errors": [asdict(e) for e in errors],
    }


def _print_report(report: dict, *, show_errors: int) -> None:
    s = report["summary"]
    print("=" * 72)
    print("Phase 1 Baseline 評測報告（純 libchewing，記憶體隔離詞庫，未接語言模型）")
    print("=" * 72)
    print(f"總句數             : {s['total_sentences']}（長度不齊：{s['length_mismatch_sentences']}）")
    print(f"整句全對率 (嚴格)  : {s['sentence_accuracy']*100:.2f}% ({s['exact_sentences']}/{s['total_sentences']})")
    print(f"整句全對率 (忽略他她): {s['equiv_sentence_accuracy']*100:.2f}% ({s['equiv_sentences']}/{s['total_sentences']})")
    print(f"逐字正確率 (嚴格)  : {s['char_accuracy']*100:.2f}% ({s['correct_zhuyin_chars']}/{s['total_zhuyin_chars']})")
    print(
        f"逐字正確率 (忽略他她): {s['equiv_char_accuracy']*100:.2f}% "
        f"({s['equiv_correct_zhuyin_chars']}/{s['total_zhuyin_chars']}，他她/你妳差異：{s['pronoun_only_char_diffs']} 字)"
    )
    print(f"平均 / P95 耗時    : {s['avg_latency_ms']:.2f} ms / {s['p95_latency_ms']:.2f} ms")
    print()

    print("--- 各分類表現（括號內為忽略 他/她、你/妳） ---")
    for cat, stats in report["by_category"].items():
        s_acc = stats["exact_sents"] / stats["sents"] * 100 if stats["sents"] else 0.0
        se_acc = stats["equiv_sents"] / stats["sents"] * 100 if stats["sents"] else 0.0
        c_acc = stats["correct_chars"] / stats["chars"] * 100 if stats["chars"] else 0.0
        ce_acc = stats["equiv_correct_chars"] / stats["chars"] * 100 if stats["chars"] else 0.0
        print(
            f"  {cat:<15s} | 句 {s_acc:5.1f}% ({se_acc:5.1f}%) | "
            f"字 {c_acc:5.2f}% ({ce_acc:5.2f}%)"
        )
    print()

    rb = s["rank_buckets"]
    err_total = max(s["error_count"], 1)
    print("--- 猜錯字的正確答案順位分布（驗證 1 / 3 / 20 三級假設） ---")
    print(f"  前 3 名內 (1~3)    : {rb['rank_1_to_3']:4d} ({rb['rank_1_to_3']/err_total*100:5.1f}%)")
    print(f"  第 4~20 名         : {rb['rank_4_to_20']:4d} ({rb['rank_4_to_20']/err_total*100:5.1f}%)")
    print(f"  超過 20 名或找不到 : {rb['rank_over_20_or_missing']:4d} ({rb['rank_over_20_or_missing']/err_total*100:5.1f}%)")
    print(
        f"  👉 理論上限（若重排模型全救回）: Top-3 = {s['oracle_char_acc_top3']*100:.2f}% | "
        f"Top-20 = {s['oracle_char_acc_top20']*100:.2f}%"
    )
    print()

    if show_errors > 0 and report["sentence_errors"]:
        print(f"--- 錯誤句子範例（顯示前 {min(show_errors, len(report['sentence_errors']))} 句） ---")
        for item in report["sentence_errors"][:show_errors]:
            print(f"  [{item['id']}/{item['category']}]")
            print(f"    預期: {item['gold']}")
            print(f"    預測: {item['pred']}")
        print()

    if show_errors > 0 and report["char_errors"]:
        print(f"--- 單字錯誤與候選順位範例（顯示前 {min(show_errors, len(report['char_errors']))} 筆） ---")
        for e in report["char_errors"][:show_errors]:
            print(
                f"  [{e['sample_id']}@{e['pos_in_sentence']}] {e['pred_char']} -> 正解 {e['gold_char']} "
                f"({e['zhuyin']}) | 字順位={e['char_rank']} 詞命中={e['phrase_match']}({e['phrase_rank']}) | "
                f"前5詞={e['top5_phrases']} 前5字={e['top10_chars'][:5]}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate pure libchewing baseline on a Phase 1 JSONL dataset."
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        default=ROOT / "data" / "eval.jsonl",
        help="Path to JSONL evaluation dataset (default: data/eval.jsonl)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=30,
        help="Max candidates collected per length bucket (default: 30)",
    )
    parser.add_argument(
        "--show-errors",
        type=int,
        default=15,
        help="Number of error examples to print (default: 15)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to save detailed JSON report (e.g., results/baseline.json)",
    )
    parser.add_argument(
        "--lib-path",
        type=str,
        default=None,
        help="Optional explicit path to libchewing shared library",
    )
    args = parser.parse_args(argv)

    if not args.dataset.exists():
        raise SystemExit(
            f"Dataset not found: {args.dataset}\n"
            "Generate it first with:\n"
            "  python3 scripts/build_dataset.py"
        )

    samples: list[dict] = []
    with args.dataset.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    with ChewingEngine(lib_path=args.lib_path) as engine:
        report = evaluate_dataset(engine, samples, max_candidates=args.max_candidates)

    _print_report(report, show_errors=args.show_errors)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整報告已存至：{args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
