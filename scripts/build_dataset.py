"""Phase 1 dataset builder: convert Traditional Chinese sentences into Daqian keystroke benchmarks.

Supports:
1. Built-in curated terminal/homophone set (`data/custom_sentences.jsonl`)
2. Cloned `onebula/sighan_raw` repo (`--sighan-dir path/to/sighan_raw/pair_data/traditional`)
3. Any plain UTF-8 text file with one Traditional Chinese sentence per line (`--txt`)

Backends for Chinese -> Zhuyin conversion:
- `pypinyin` (fast, lightweight, offline: `pip install pypinyin`)
- `g2pw`     (higher Taiwanese polyphone accuracy: `pip install g2pw`)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.keymap import zhuyin_syllable_to_keys

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

# Common Mainland (pypinyin) -> Taiwan Mandarin Zhuyin overrides for cleaner baseline datasets.
# Multi-char phrases are matched first (longest match), then single-char overrides.
TW_PHRASE_OVERRIDES: dict[str, list[str]] = {
    "檔案": ["ㄉㄤˇ", "ㄢˋ"],
    "資料夾": ["ㄗ", "ㄌㄧㄠˋ", "ㄐㄧㄚˊ"],
    "訊息": ["ㄒㄩㄣˋ", "ㄒㄧˊ"],
    "消息": ["ㄒㄧㄠ", "ㄒㄧˊ"],
    "休息": ["ㄒㄧㄡ", "ㄒㄧˊ"],
    "伺服器": ["ㄙˋ", "ㄈㄨˊ", "ㄑㄧˋ"],
    "期中": ["ㄑㄧˊ", "ㄓㄨㄥ"],
    "期末": ["ㄑㄧˊ", "ㄇㄛˋ"],
    "星期": ["ㄒㄧㄥ", "ㄑㄧˊ"],
    "日期": ["ㄖˋ", "ㄑㄧˊ"],
    "調整": ["ㄊㄧㄠˊ", "ㄓㄥˇ"],
    "垃圾": ["ㄌㄜˋ", "ㄙㄜˋ"],
    "研究": ["ㄧㄢˊ", "ㄐㄧㄡˋ"],
    "品質": ["ㄆㄧㄣˇ", "ㄓˊ"],
    "角色": ["ㄐㄩㄝˊ", "ㄙㄜˋ"],
    "點擊": ["ㄉㄧㄢˇ", "ㄐㄧˊ"],
    "攻擊": ["ㄍㄨㄥ", "ㄐㄧˊ"],
    "企業": ["ㄑㄧˋ", "ㄧㄝˋ"],
    "危險": ["ㄨㄟˊ", "ㄒㄧㄢˇ"],
    "法國": ["ㄈㄚˋ", "ㄍㄨㄛˊ"],
    "包括": ["ㄅㄠ", "ㄍㄨㄚ"],
    "應該": ["ㄧㄥ", "ㄍㄞ"],
    "因為": ["ㄧㄣ", "ㄨㄟˋ"],
    "作為": ["ㄗㄨㄛˋ", "ㄨㄟˊ"],
    "微軟": ["ㄨㄟˊ", "ㄖㄨㄢˇ"],
}

TW_CHAR_OVERRIDES: dict[str, str] = {
    "檔": "ㄉㄤˇ",
    "期": "ㄑㄧˊ",
    "息": "ㄒㄧˊ",
    "夾": "ㄐㄧㄚˊ",
    "微": "ㄨㄟˊ",
    "液": "ㄧㄝˋ",
    "績": "ㄐㄧ",
    "擊": "ㄐㄧˊ",
    "企": "ㄑㄧˋ",
}

_SORTED_TW_PHRASES = sorted(TW_PHRASE_OVERRIDES.keys(), key=len, reverse=True)


def _apply_tw_overrides(chunk: str, syllables: list[str]) -> list[str]:
    """Patch pypinyin output with common Taiwan Mandarin readings."""
    if len(syllables) != len(chunk):
        return syllables
    out = list(syllables)
    locked = [False] * len(chunk)

    # 1. Multi-character phrase overrides (longest first)
    for phrase in _SORTED_TW_PHRASES:
        start = 0
        plen = len(phrase)
        while True:
            idx = chunk.find(phrase, start)
            if idx == -1:
                break
            if not any(locked[idx : idx + plen]):
                out[idx : idx + plen] = TW_PHRASE_OVERRIDES[phrase]
                for k in range(idx, idx + plen):
                    locked[k] = True
            start = idx + plen

    # 2. Single-character overrides for unlocked positions
    for i, ch in enumerate(chunk):
        if not locked[i] and ch in TW_CHAR_OVERRIDES:
            out[i] = TW_CHAR_OVERRIDES[ch]

    return out


def _make_zhuyin_converter(backend: str, *, tw_fix: bool = True) -> Callable[[str], list[str]]:
    """Return a function `convert(cjk_chunk) -> list[zhuyin_syllable]`."""
    if backend == "pypinyin":
        try:
            from pypinyin import Style, pinyin
        except ImportError as exc:
            raise SystemExit(
                "Missing dependency `pypinyin`. Install it with:\n"
                "  pip install pypinyin"
            ) from exc

        def convert_pypinyin(chunk: str) -> list[str]:
            rows = pinyin(chunk, style=Style.BOPOMOFO, strict=False, errors="ignore")
            out: list[str] = []
            for row in rows:
                if row and row[0]:
                    out.append(row[0])
            if tw_fix:
                out = _apply_tw_overrides(chunk, out)
            return out

        return convert_pypinyin

    if backend == "g2pw":
        try:
            from g2pw import G2PWConverter
        except ImportError as exc:
            raise SystemExit(
                "Missing dependency `g2pw`. Install it with:\n"
                "  pip install g2pw"
            ) from exc

        conv = G2PWConverter(style="bopomofo", enable_non_tradional_chinese=False)

        def convert_g2pw(chunk: str) -> list[str]:
            res = conv(chunk)[0]
            return [s for s in res if s]

        return convert_g2pw

    raise ValueError(f"Unsupported backend: {backend}")


def sentence_to_sample(
    text: str,
    converter: Callable[[str], list[str]],
    *,
    strip_existing_backticks: bool = True,
) -> tuple[str, str, str] | None:
    """Convert a sentence into `(clean_text, zhuyin_display, daqian_keys)`.

    Non-CJK characters (punctuation, English words) are automatically wrapped
    in backticks `` `...` `` so `e2c.parser.parse_input` preserves them verbatim.
    """
    clean_text = text.replace("`", "") if strip_existing_backticks else text
    clean_text = clean_text.strip()
    if not clean_text:
        return None

    key_parts: list[str] = []
    zhuyin_parts: list[str] = []
    pos = 0

    for match in CJK_RE.finditer(clean_text):
        start, end = match.span()
        if start > pos:
            literal = clean_text[pos:start]
            key_parts.append(f"`{literal}`")
            zhuyin_parts.append(f"`{literal}`")

        cjk_chunk = match.group(0)
        syllables = converter(cjk_chunk)
        if len(syllables) != len(cjk_chunk):
            # Skip rare characters that could not be mapped 1-to-1 to Zhuyin
            return None

        try:
            chunk_keys = "".join(zhuyin_syllable_to_keys(s) for s in syllables)
        except ValueError:
            return None

        key_parts.append(chunk_keys)
        zhuyin_parts.append(" ".join(syllables))
        pos = end

    if pos < len(clean_text):
        literal = clean_text[pos:]
        key_parts.append(f"`{literal}`")
        zhuyin_parts.append(f"`{literal}`")

    return clean_text, " ".join(zhuyin_parts), "".join(key_parts)


def load_custom_jsonl(path: Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                {
                    "id": str(obj.get("id", f"custom_{len(items)+1:03d}")),
                    "category": str(obj.get("category", "custom")),
                    "source": "custom",
                    "text": str(obj["text"]),
                }
            )
    return items


def load_sighan_dir(sighan_dir: Path, *, max_len: int = 40, min_len: int = 6) -> list[dict[str, str]]:
    """Load clean target sentences from `onebula/sighan_raw/pair_data/traditional`."""
    if not sighan_dir.exists():
        raise SystemExit(f"SIGHAN directory not found: {sighan_dir}")

    seen: set[str] = set()
    items: list[dict[str, str]] = []

    files = sorted(
        p
        for p in sighan_dir.rglob("*")
        if p.is_file()
        and p.suffix in {".txt", ".tsv", ""}
        and "error" not in p.name.lower()
    )
    for file_path in files:
        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Typical pair_data format: `<src>\t<tgt>` (or `<id>\t<src>\t<tgt>`)
                cols = line.split("\t")
                target = cols[-1].strip()
                # Remove internal spaces sometimes present in tokenized SIGHAN files
                target = re.sub(r"\s+", "", target)
                cjk_count = sum(len(m.group(0)) for m in CJK_RE.finditer(target))
                if cjk_count < min_len or len(target) > max_len:
                    continue
                if target in seen:
                    continue
                seen.add(target)
                items.append(
                    {
                        "id": f"sighan_{len(items)+1:04d}",
                        "category": "sighan",
                        "source": file_path.name,
                        "text": target,
                    }
                )
    return items


def load_plain_txt(path: Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            items.append(
                {
                    "id": f"txt_{len(items)+1:04d}",
                    "category": "txt",
                    "source": path.name,
                    "text": text,
                }
            )
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Phase 1 `(keys, zhuyin, text)` JSONL evaluation dataset."
    )
    parser.add_argument(
        "--backend",
        choices=["pypinyin", "g2pw"],
        default="pypinyin",
        help="Chinese-to-Zhuyin conversion backend (default: pypinyin; use g2pw for better polyphones)",
    )
    parser.add_argument(
        "--custom",
        type=Path,
        default=ROOT / "data" / "custom_sentences.jsonl",
        help="Path to curated custom sentences JSONL",
    )
    parser.add_argument(
        "--no-custom",
        action="store_true",
        help="Skip including custom_sentences.jsonl",
    )
    parser.add_argument(
        "--sighan-dir",
        type=Path,
        default=None,
        help="Optional path to `sighan_raw/pair_data/traditional` directory",
    )
    parser.add_argument(
        "--sighan-limit",
        type=int,
        default=200,
        help="Max number of SIGHAN sentences to sample (default: 200)",
    )
    parser.add_argument(
        "--txt",
        type=Path,
        default=None,
        help="Optional plain UTF-8 text file (1 sentence per line)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when sampling SIGHAN sentences",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "data" / "eval.jsonl",
        help="Output JSONL path (default: data/eval.jsonl)",
    )
    args = parser.parse_args(argv)

    raw_items: list[dict[str, str]] = []
    if not args.no_custom and args.custom.exists():
        raw_items.extend(load_custom_jsonl(args.custom))

    if args.sighan_dir is not None:
        sighan_items = load_sighan_dir(args.sighan_dir)
        rng = random.Random(args.seed)
        if len(sighan_items) > args.sighan_limit:
            sighan_items = rng.sample(sighan_items, args.sighan_limit)
        raw_items.extend(sighan_items)

    if args.txt is not None:
        raw_items.extend(load_plain_txt(args.txt))

    if not raw_items:
        raise SystemExit("No input sentences loaded.")

    converter = _make_zhuyin_converter(args.backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with args.output.open("w", encoding="utf-8") as out_f:
        for item in raw_items:
            converted = sentence_to_sample(item["text"], converter)
            if converted is None:
                skipped += 1
                continue
            clean_text, zhuyin_disp, keys = converted
            record = {
                "id": item["id"],
                "category": item["category"],
                "source": item["source"],
                "text": clean_text,
                "zhuyin": zhuyin_disp,
                "keys": keys,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"Built dataset: {args.output} "
        f"(written={written}, skipped={skipped}, backend={args.backend})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
