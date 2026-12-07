"""Part B pipeline: clean raw human messages, split sentences, apply quality filter, and generate Taiwan Zhuyin/keys.

Stages:
  1. `clean`: Strip conv_uuid / conv_name / msg_uuid / created_at, remove code blocks / URLs /
     file paths / pasted noise, split into 6-40 CJK sentences, deduplicate -> `cleaned_candidates.jsonl`.
  2. `convert`: Apply optional quality filter JSONL (`keep: true/false`), convert Traditional
     Chinese text to Taiwan Zhuyin + Daqian keys (reusing `data/v2/build_v2.py` rules + extended
     Taiwan phrase overrides), self-check round-trip key parsing, and split into `dev` / `test`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2c.chewing_engine import is_traditional_text
from e2c.keymap import split_keystrokes_to_syllables, zhuyin_syllable_to_keys
from e2c.parser import parse_input

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
URL_RE = re.compile(r"https?://\S+")
WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'`<>|]+")
UNIX_PATH_RE = re.compile(r"(?:^|(?<=\s))(?:/|~/)[\w.\-/]+")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)、])\s*")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|\n+")


def _load_v2_module():
    v2_path = ROOT / "data" / "v2" / "build_v2.py"
    if not v2_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("build_v2", v2_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Extended Taiwan phrase overrides on top of data/v2/build_v2.py
EXTRA_TW_PHRASES: dict[str, list[str]] = {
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
    "便宜": ["ㄆㄧㄢˊ", "ㄧˊ"],
    "意思": ["ㄧˋ", "ㄙ"],
    "軟體": ["ㄖㄨㄢˇ", "ㄊㄧˇ"],
    "硬體": ["ㄧㄥˋ", "ㄊㄧˇ"],
    "記憶體": ["ㄐㄧˋ", "ㄧˋ", "ㄊㄧˇ"],
    "處理器": ["ㄔㄨˇ", "ㄌㄧˇ", "ㄑㄧˋ"],
    "瀏覽器": ["ㄌㄧㄡˊ", "ㄌㄢˇ", "ㄑㄧˋ"],
    "編輯器": ["ㄅㄧㄢ", "ㄐㄧˊ", "ㄑㄧˋ"],
    "執行檔": ["ㄓˊ", "ㄒㄧㄥˊ", "ㄉㄤˇ"],
    "資料": ["ㄗ", "ㄌㄧㄠˋ"],
    "同步": ["ㄊㄨㄥˊ", "ㄅㄨˋ"],
    "效率": ["ㄒㄧㄠˋ", "ㄌㄩˋ"],
    "機率": ["ㄐㄧ", "ㄌㄩˋ"],
    "頻率": ["ㄆㄧㄣˊ", "ㄌㄩˋ"],
    "解析度": ["ㄐㄧㄝˇ", "ㄒㄧ", "ㄉㄨˋ"],
    "影片": ["ㄧㄥˇ", "ㄆㄧㄢˋ"],
    "圖片": ["ㄊㄨˊ", "ㄆㄧㄢˋ"],
    "介面": ["ㄐㄧㄝˋ", "ㄇㄧㄢˋ"],
    "預設": ["ㄩˋ", "ㄕㄜˋ"],
    "設定": ["ㄕㄜˋ", "ㄉㄧㄥˋ"],
    "測試": ["ㄘㄜˋ", "ㄕˋ"],
    "專案": ["ㄓㄨㄢ", "ㄢˋ"],
    "模型": ["ㄇㄛˊ", "ㄒㄧㄥˊ"],
    "演算法": ["ㄧㄢˇ", "ㄙㄨㄢˋ", "ㄈㄚˇ"],
    "準確率": ["ㄓㄨㄣˇ", "ㄑㄩㄝˋ", "ㄌㄩˋ"],
    "剪貼簿": ["ㄐㄧㄢˇ", "ㄊㄧㄝ", "ㄅㄨˋ"],
    "終端機": ["ㄓㄨㄥ", "ㄉㄨㄢ", "ㄐㄧ"],
    "指令": ["ㄓˇ", "ㄌㄧㄥˋ"],
    "環境": ["ㄏㄨㄢˊ", "ㄐㄧㄥˋ"],
    "系統": ["ㄒㄧˋ", "ㄊㄨㄥˇ"],
    "網路": ["ㄨㄤˇ", "ㄌㄨˋ"],
    "帳號": ["ㄓㄤˋ", "ㄏㄠˋ"],
    "權限": ["ㄑㄩㄢˊ", "ㄒㄧㄢˋ"],
    "儲存": ["ㄔㄨˇ", "ㄘㄨㄣˊ"],
    "開發": ["ㄎㄞ", "ㄈㄚ"],
    "學習": ["ㄒㄩㄝˊ", "ㄒㄧˊ"],
    "翻譯": ["ㄈㄢ", "ㄧˋ"],
    "比對": ["ㄅㄧˇ", "ㄉㄨㄟˋ"],
    "比較": ["ㄅㄧˇ", "ㄐㄧㄠˋ"],
    "較好": ["ㄐㄧㄠˋ", "ㄏㄠˇ"],
    "結果": ["ㄐㄧㄝˊ", "ㄍㄨㄛˇ"],
    "解決": ["ㄐㄧㄝˇ", "ㄐㄩㄝˊ"],
    "解釋": ["ㄐㄧㄝˇ", "ㄕˋ"],
    "覺得": ["ㄐㄩㄝˊ", "ㄉㄜ˙"],
    "發現": ["ㄈㄚ", "ㄒㄧㄢˋ"],
    "提供": ["ㄊㄧˊ", "ㄍㄨㄥ"],
    "程式": ["ㄔㄥˊ", "ㄕˋ"],
    "設計": ["ㄕㄜˋ", "ㄐㄧˋ"],
    "評估": ["ㄆㄧㄥˊ", "ㄍㄨ"],
    "方案": ["ㄈㄤ", "ㄢˋ"],
    "分析": ["ㄈㄣ", "ㄒㄧ"],
    "穩定": ["ㄨㄣˇ", "ㄉㄧㄥˋ"],
    "速度": ["ㄙㄨˋ", "ㄉㄨˋ"],
    "壓縮": ["ㄧㄚ", "ㄙㄨㄛ"],
    "解壓縮": ["ㄐㄧㄝˇ", "ㄧㄚ", "ㄙㄨㄛ"],
    "相容": ["ㄒㄧㄤ", "ㄖㄨㄥˊ"],
    "差異": ["ㄔㄚ", "ㄧˋ"],
    "不同": ["ㄅㄨˋ", "ㄊㄨㄥˊ"],
    "不會": ["ㄅㄨˋ", "ㄏㄨㄟˋ"],
    "不能": ["ㄅㄨˋ", "ㄋㄥˊ"],
    "不用": ["ㄅㄨˋ", "ㄩㄥˋ"],
    "不要": ["ㄅㄨˋ", "ㄧㄠˋ"],
    "不錯": ["ㄅㄨˋ", "ㄘㄨㄛˋ"],
    "不是": ["ㄅㄨˋ", "ㄕˋ"],
    "一個": ["ㄧ", "ㄍㄜˋ"],
    "一下": ["ㄧ", "ㄒㄧㄚˋ"],
    "一樣": ["ㄧ", "ㄧㄤˋ"],
    "一起": ["ㄧ", "ㄑㄧˇ"],
    "一直": ["ㄧ", "ㄓˊ"],
    "一般": ["ㄧ", "ㄅㄢ"],
    "以及": ["ㄧˇ", "ㄐㄧˊ"],
    "以後": ["ㄧˇ", "ㄏㄡˋ"],
    "以前": ["ㄧˇ", "ㄑㄧㄢˊ"],
    "以上": ["ㄧˇ", "ㄕㄤˋ"],
    "以下": ["ㄧˇ", "ㄒㄧㄚˋ"],
    "因為": ["ㄧㄣ", "ㄨㄟˋ"],
    "所以": ["ㄙㄨㄛˇ", "ㄧˇ"],
    "而且": ["ㄦˊ", "ㄑㄧㄝˇ"],
    "但是": ["ㄉㄢˋ", "ㄕˋ"],
    "如果": ["ㄖㄨˊ", "ㄍㄨㄛˇ"],
    "或者": ["ㄏㄨㄛˋ", "ㄓㄜˇ"],
    "還是": ["ㄏㄞˊ", "ㄕˋ"],
    "什麼": ["ㄕㄜˊ", "ㄇㄜ˙"],
    "怎麼": ["ㄗㄣˇ", "ㄇㄜ˙"],
    "這麼": ["ㄓㄜˋ", "ㄇㄜ˙"],
    "那麼": ["ㄋㄚˋ", "ㄇㄜ˙"],
    "這些": ["ㄓㄜˋ", "ㄒㄧㄝ"],
    "那些": ["ㄋㄚˋ", "ㄒㄧㄝ"],
    "這個": ["ㄓㄜˋ", "ㄍㄜˋ"],
    "那個": ["ㄋㄚˋ", "ㄍㄜˋ"],
    "東西": ["ㄉㄨㄥ", "ㄒㄧ"],
    "事情": ["ㄕˋ", "ㄑㄧㄥˊ"],
    "問題": ["ㄨㄣˋ", "ㄊㄧˊ"],
    "地方": ["ㄉㄧˋ", "ㄈㄤ"],
    "時候": ["ㄕˊ", "ㄏㄡˋ"],
    "時間": ["ㄕˊ", "ㄐㄧㄢ"],
    "朋友": ["ㄆㄥˊ", "ㄧㄡˇ"],
    "知道": ["ㄓ", "ㄉㄠˋ"],
    "已經": ["ㄧˇ", "ㄐㄧㄥ"],
    "可能": ["ㄎㄜˇ", "ㄋㄥˊ"],
    "可以": ["ㄎㄜˇ", "ㄧˇ"],
    "需要": ["ㄒㄩ", "ㄧㄠˋ"],
    "沒有": ["ㄇㄟˊ", "ㄧㄡˇ"],
    "怎麼辦": ["ㄗㄣˇ", "ㄇㄜ˙", "ㄅㄢˋ"],
    "差不多": ["ㄔㄚ", "ㄅㄨˋ", "ㄉㄨㄛ"],
    "基本上": ["ㄐㄧ", "ㄅㄣˇ", "ㄕㄤˋ"],
    "實際上": ["ㄕˊ", "ㄐㄧˋ", "ㄕㄤˋ"],
    "簡單來說": ["ㄐㄧㄢˇ", "ㄉㄢ", "ㄌㄞˊ", "ㄕㄨㄛ"],
    "看得到": ["ㄎㄢˋ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "找得到": ["ㄓㄠˇ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "買得到": ["ㄇㄞˇ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "做得到": ["ㄗㄨㄛˋ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "想得到": ["ㄒㄧㄤˇ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "聽得到": ["ㄊㄧㄥ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "用得到": ["ㄩㄥˋ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "拿得到": ["ㄋㄚˊ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "讀得到": ["ㄉㄨˊ", "ㄉㄜ˙", "ㄉㄠˋ"],
    "長這樣": ["ㄓㄤˇ", "ㄓㄜˋ", "ㄧㄤˋ"],
    "長怎樣": ["ㄓㄤˇ", "ㄗㄣˇ", "ㄧㄤˋ"],
    "長得": ["ㄓㄤˇ", "ㄉㄜ˙"],
}

_SORTED_EXTRA_PHRASES = sorted(EXTRA_TW_PHRASES.keys(), key=len, reverse=True)


def fullwidth_alnum_to_half(s: str) -> str:
    return "".join(
        unicodedata.normalize("NFKC", ch) if ("\uff01" <= ch <= "\uff5e" and ch.isalnum()) else ch
        for ch in s
    )


def clean_message_to_sentences(raw_text: str, *, min_cjk: int = 6, max_cjk: int = 40) -> list[str]:
    """Rule-based cleanup of one raw human message into candidate sentences."""
    if not raw_text:
        return []
    # 1. Remove fenced code blocks completely
    text = CODE_BLOCK_RE.sub("\n", raw_text)
    # 2. Unwrap markdown links `[label](url)` -> `label`, then strip bare URLs
    text = MARKDOWN_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub("", text)
    # 3. Strip Windows & Unix absolute file paths (pasted paths are not Zhuyin input)
    text = WIN_PATH_RE.sub("", text)
    text = UNIX_PATH_RE.sub("", text)
    # 4. Remove markdown inline backticks (backticks are reserved for literal escapes in keys)
    text = text.replace("`", "")
    # 5. Normalize fullwidth ASCII alphanumerics
    text = fullwidth_alnum_to_half(text)

    out: list[str] = []
    for chunk in SENT_SPLIT_RE.split(text):
        s = chunk.strip()
        if not s:
            continue
        # Skip markdown headings, blockquotes, table rows, or XML/tag lines
        if s.startswith(("#", ">", "|", "<")):
            continue
        s = LIST_PREFIX_RE.sub("", s).strip()
        # Collapse excessive internal whitespace
        s = re.sub(r"[ \t]+", " ", s).strip()
        if not s:
            continue

        cjk_chars = CJK_CHAR_RE.findall(s)
        cjk_count = len(cjk_chars)
        if cjk_count < min_cjk or cjk_count > max_cjk:
            continue
        # Drop sentences that are overly long due to huge pasted English/log blobs
        if len(s) > 90:
            continue
        # Drop sentences containing Simplified-only characters
        if not all(is_traditional_text(ch) for ch in cjk_chars):
            continue
        out.append(s)

    return out


def stage_clean(src_path: Path, out_path: Path, *, min_cjk: int = 6, max_cjk: int = 40) -> int:
    seen: set[str] = set()
    candidates: list[dict[str, str]] = []

    with src_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_text = str(obj.get("text", ""))
            for sent in clean_message_to_sentences(raw_text, min_cjk=min_cjk, max_cjk=max_cjk):
                if sent in seen:
                    continue
                seen.add(sent)
                candidates.append(
                    {
                        "id": f"pb_{len(candidates) + 1:03d}",
                        "category": "partB",
                        "source": "partB",
                        "text": sent,
                    }
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in candidates:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[clean] 輸出 {len(candidates)} 句去重候選（已去除所有 conv_uuid / conv_name / msg_uuid / created_at）-> {out_path}")
    return len(candidates)


def _make_taiwan_zhuyin_converter() -> Callable[[str], tuple[list[str], bool]]:
    """Build a Taiwan Mandarin Zhuyin converter combining pypinyin + build_v2.py + phrase rules."""
    try:
        from pypinyin import Style, pinyin
    except ImportError as exc:
        raise SystemExit("Missing `pypinyin`. Run with `uv run --with pypinyin` or `pip install pypinyin`.") from exc

    v2 = _load_v2_module()
    tw_char = getattr(v2, "TW", {}) if v2 else {}
    neutral_fix = getattr(v2, "NEUTRAL_FIX", {}) if v2 else {}
    ctx_rule = getattr(v2, "ctx_rule", None) if v2 else None

    def normalize_syllable(s: str) -> str:
        # Ensure light tone ˙ is at the end (matching partA/dev.jsonl format: ㄉㄜ˙, ㄇㄣ˙)
        s = s.strip()
        if s.startswith("˙") and len(s) > 1:
            s = s[1:] + "˙"
        return s

    def convert_chunk(cjk_chunk: str, full_text: str, chunk_offset: int) -> tuple[list[str], bool]:
        rows = pinyin(cjk_chunk, style=Style.BOPOMOFO, strict=False, errors="ignore")
        syls = [normalize_syllable(row[0]) for row in rows if row and row[0]]
        if len(syls) != len(cjk_chunk):
            return [], True

        locked = [False] * len(cjk_chunk)
        needs_review = False

        # 1. Longest Taiwan phrase overrides
        for phrase in _SORTED_EXTRA_PHRASES:
            start = 0
            plen = len(phrase)
            while True:
                idx = cjk_chunk.find(phrase, start)
                if idx == -1:
                    break
                if not any(locked[idx : idx + plen]):
                    syls[idx : idx + plen] = EXTRA_TW_PHRASES[phrase]
                    for k in range(idx, idx + plen):
                        locked[k] = True
                start = idx + plen

        # 2. Apply build_v2.py char rules, neutral tone fixes, and context polyphone rules
        for i, ch in enumerate(cjk_chunk):
            if not locked[i]:
                if ch in tw_char:
                    syls[i] = normalize_syllable(tw_char[ch])
                if (ch, syls[i]) in neutral_fix:
                    syls[i] = normalize_syllable(neutral_fix[(ch, syls[i])])
            # Context polyphone rule uses the FULL sentence context
            if ctx_rule is not None:
                res = ctx_rule(full_text, chunk_offset + i)
                if res is not None:
                    new_syl, _rule_name, rv = res
                    if not locked[i]:
                        syls[i] = normalize_syllable(new_syl)
                        needs_review = needs_review or bool(rv)

        return syls, needs_review

    return convert_chunk


def convert_sentence_record(
    item: dict[str, str],
    convert_chunk: Callable[[str, str, int], tuple[list[str], bool]],
) -> dict | None:
    text = item["text"]
    zhuyin_list: list[str] = []
    key_parts: list[str] = []
    needs_review = False
    pos = 0

    for match in CJK_RUN_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            lit = text[pos:start]
            zhuyin_list.append(f"`{lit}`")
            key_parts.append(f"`{lit}`")

        chunk = match.group(0)
        syls, rv = convert_chunk(chunk, text, start)
        if len(syls) != len(chunk):
            return None
        needs_review = needs_review or rv

        try:
            keys = "".join(zhuyin_syllable_to_keys(s) for s in syls)
        except ValueError:
            return None

        zhuyin_list.extend(syls)
        key_parts.append(keys)
        pos = end

    if pos < len(text):
        lit = text[pos:]
        zhuyin_list.append(f"`{lit}`")
        key_parts.append(f"`{lit}`")

    keys_str = "".join(key_parts)

    # Round-trip self-check: parsing `keys_str` back must exactly match `zhuyin_list`
    rebuilt: list[str] = []
    for seg in parse_input(keys_str):
        if seg.kind == "literal":
            rebuilt.append(f"`{seg.text}`")
        else:
            rebuilt.extend(tok.zhuyin for tok in split_keystrokes_to_syllables(seg.text))
    if rebuilt != zhuyin_list:
        raise ValueError(f"Round-trip mismatch for {item['id']}: {rebuilt} != {zhuyin_list}")

    return {
        "id": item["id"],
        "category": item.get("category", "partB"),
        "source": item.get("source", "partB"),
        "text": text,
        "zhuyin": " ".join(zhuyin_list),
        "keys": keys_str,
        "zhuyin_list": zhuyin_list,
        "needs_review": needs_review,
    }


def stage_convert(
    cleaned_path: Path,
    *,
    filter_path: Path | None,
    out_all: Path,
    parta_dev: Path | None,
    out_dev: Path | None,
    out_test: Path | None,
    partb_dev: Path | None,
    partb_test: Path | None,
    test_ratio: float = 0.4,
    seed: int = 42,
) -> None:
    items = [json.loads(l) for l in cleaned_path.open("r", encoding="utf-8") if l.strip()]

    if filter_path is not None and filter_path.exists():
        decisions: dict[str, bool] = {}
        for l in filter_path.open("r", encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            obj = json.loads(l)
            decisions[str(obj["id"])] = bool(obj.get("keep", False))
        before = len(items)
        items = [it for it in items if decisions.get(it["id"], False)]
        print(f"[filter] 套用審查結果 {filter_path.name}：{before} -> 保留 {len(items)} 句（移除 {before - len(items)} 句）")

    convert_chunk = _make_taiwan_zhuyin_converter()
    records: list[dict] = []
    skipped = 0
    for it in items:
        rec = convert_sentence_record(it, convert_chunk)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)

    out_all.parent.mkdir(parents=True, exist_ok=True)
    with out_all.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    review_cnt = sum(1 for r in records if r["needs_review"])
    print(f"[convert] 產生 Part B 完整資料：{len(records)} 句（跳過 {skipped} 句，needs_review={review_cnt}）-> {out_all}")

    # Deterministic dev / test split for Part B
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_test = max(1, int(round(len(records) * test_ratio))) if records else 0
    test_idx_set = set(indices[:n_test])
    pb_dev = [r for i, r in enumerate(records) if i not in test_idx_set]
    pb_test = [r for i, r in enumerate(records) if i in test_idx_set]

    if partb_dev is not None:
        with partb_dev.open("w", encoding="utf-8") as f:
            for r in pb_dev:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if partb_test is not None:
        with partb_test.open("w", encoding="utf-8") as f:
            for r in pb_test:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Combined dev.jsonl = partA/dev.jsonl + partB dev; test.jsonl = partB test (strictly held out)
    if out_dev is not None:
        combined_dev: list[dict] = []
        if parta_dev is not None and parta_dev.exists():
            combined_dev.extend(
                json.loads(l) for l in parta_dev.open("r", encoding="utf-8") if l.strip()
            )
        combined_dev.extend(pb_dev)
        with out_dev.open("w", encoding="utf-8") as f:
            for r in combined_dev:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[split] 合併 dev.jsonl = {len(combined_dev)} 句 "
            f"(PartA={len(combined_dev) - len(pb_dev)} + PartB_dev={len(pb_dev)}) -> {out_dev}"
        )

    if out_test is not None:
        with out_test.open("w", encoding="utf-8") as f:
            for r in pb_test:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[split] 保留 test.jsonl = {len(pb_test)} 句 (PartB_test，請留到最後定案才跑) -> {out_test}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean Part B human messages and add Taiwan Zhuyin/keys.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_clean = sub.add_parser("clean", help="Strip metadata, clean noise, split 6-40 CJK sentences")
    p_clean.add_argument("--src", type=Path, default=ROOT / "data" / "partB" / "human_messages.jsonl")
    p_clean.add_argument("-o", "--output", type=Path, default=ROOT / "data" / "partB" / "cleaned_candidates.jsonl")
    p_clean.add_argument("--min-cjk", type=int, default=6)
    p_clean.add_argument("--max-cjk", type=int, default=40)

    p_conv = sub.add_parser("convert", help="Apply optional filter, add Zhuyin/keys, and split dev/test")
    p_conv.add_argument("--src", type=Path, default=ROOT / "data" / "partB" / "cleaned_candidates.jsonl")
    p_conv.add_argument("--filter", type=Path, default=None, help="Optional filter JSONL (`id`, `keep`)")
    p_conv.add_argument("--out-all", type=Path, default=ROOT / "data" / "partB" / "partB_all.jsonl")
    p_conv.add_argument("--parta-dev", type=Path, default=ROOT / "data" / "partA" / "dev.jsonl")
    p_conv.add_argument("--out-dev", type=Path, default=ROOT / "data" / "dev.jsonl")
    p_conv.add_argument("--out-test", type=Path, default=ROOT / "data" / "test.jsonl")
    p_conv.add_argument("--partb-dev", type=Path, default=ROOT / "data" / "partB" / "dev.jsonl")
    p_conv.add_argument("--partb-test", type=Path, default=ROOT / "data" / "partB" / "test.jsonl")
    p_conv.add_argument("--test-ratio", type=float, default=0.4)
    p_conv.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.cmd == "clean":
        stage_clean(args.src, args.output, min_cjk=args.min_cjk, max_cjk=args.max_cjk)
    elif args.cmd == "convert":
        stage_convert(
            args.src,
            filter_path=args.filter,
            out_all=args.out_all,
            parta_dev=args.parta_dev,
            out_dev=args.out_dev,
            out_test=args.out_test,
            partb_dev=args.partb_dev,
            partb_test=args.partb_test,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
