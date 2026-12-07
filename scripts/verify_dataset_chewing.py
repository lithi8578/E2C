"""Verify that every gold CJK character in a JSONL dataset exists in libchewing's candidate list.

Run in WSL / Linux where libchewing3 is installed:
    python3 scripts/verify_dataset_chewing.py -d data/dev.jsonl
    python3 scripts/verify_dataset_chewing.py -d data/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.chewing_engine import ChewingEngine, ChunkResult
from e2c.parser import Segment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit dataset keys against libchewing candidates (catches pronunciation/tone errors)."
    )
    parser.add_argument("-d", "--dataset", type=Path, required=True, help="JSONL dataset to audit")
    parser.add_argument("--max-candidates", type=int, default=80, help="Candidate depth to search")
    parser.add_argument("--limit-print", type=int, default=30, help="Max issues to print")
    args = parser.parse_args(argv)

    rows = [json.loads(l) for l in args.dataset.open("r", encoding="utf-8") if l.strip()]
    missing: list[tuple[str, int, str, str, str, list[str]]] = []
    mismatches: list[tuple[str, str, str]] = []
    total_chars = 0

    with ChewingEngine(filter_simplified=False) as engine:
        for row in rows:
            rid = str(row["id"])
            gold = str(row["text"])
            keys = str(row["keys"])
            res = engine.decode_line(keys, with_candidates=True, max_candidates=args.max_candidates)

            if len(res.default_text) != len(gold):
                mismatches.append((rid, gold, res.default_text))
                continue

            offset = 0
            for seg in res.segments:
                if isinstance(seg, Segment):
                    offset += len(seg.text)
                    continue
                assert isinstance(seg, ChunkResult)
                for p in seg.positions:
                    idx = offset + p.pos
                    if idx >= len(gold):
                        break
                    total_chars += 1
                    gch = gold[idx]
                    if p.default_char == gch or gch in p.char_candidates:
                        continue
                    # Also check if gch is inside a matching phrase candidate
                    in_phrase = any(
                        ph.startswith(gch) and gold[idx : idx + len(ph)] == ph
                        for ph in p.phrase_candidates
                    )
                    if not in_phrase:
                        ctx = gold[max(0, idx - 3) : idx + 4]
                        missing.append((rid, idx, gch, p.syllable.zhuyin, ctx, p.char_candidates[:5]))
                offset += len(seg.default_text)

    print("=" * 72)
    print(f"libchewing 讀音自檢報告：{args.dataset}")
    print("=" * 72)
    print(f"總句數：{len(rows)} | 總注音字數：{total_chars}")
    print(f"長度不齊句數：{len(mismatches)}")
    print(f"候選清單找不到的字數：{len(missing)} ({len(missing)/max(total_chars,1)*100:.3f}%)")

    if mismatches:
        print("\n--- 長度不齊（通常是無效輕聲導致吃字） ---")
        for rid, gold, pred in mismatches[: args.limit_print]:
            print(f"  [{rid}] gold({len(gold)})={gold!r} vs chewing({len(pred)})={pred!r}")

    if missing:
        print(f"\n--- 候選清單找不到的字（顯示前 {min(len(missing), args.limit_print)} 筆） ---")
        for rid, idx, gch, zy, ctx, top5 in missing[: args.limit_print]:
            print(f"  [{rid}@{idx}] 字={gch!r} 標記注音={zy} 語境={ctx!r} | chewing前5={top5}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
