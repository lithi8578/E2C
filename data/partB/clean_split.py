# -*- coding: utf-8 -*-
"""Part B 步驟 1：規則清理 + 切句（不使用模型）。

輸入 human_messages.jsonl，輸出 candidates.jsonl（交給 Haiku 篩選的候選句）。
規則：
  - 去掉程式碼區塊 ```...```；行內程式碼 `xxx` 保留內容（中英混打素材），去掉反引號
  - 去掉網址、檔案路徑、email
  - 整則超過 MAX_MSG 字的訊息視為貼上的內容，整則跳過
  - 逐行處理，跳過 markdown 表格、標題、引用、條列符號開頭的行（多半是貼上的）
  - 依 。！？；!? 與換行切句；超過 MAX_CJK 個中文字的句子再依「，」切開
  - 只保留中文字數在 MIN_CJK..MAX_CJK 之間的句子，去除表情符號，最後去重
"""
import json, re, sys

MIN_CJK, MAX_CJK, MAX_MSG = 6, 40, 500

CODE_BLOCK = re.compile(r'```.*?```', re.S)
URL = re.compile(r'https?://\S+|www\.\S+')
EMAIL = re.compile(r'\S+@\S+\.\S+')
PATH = re.compile(r'(?:[A-Za-z]:\\[^\s，。]*|~?/[\w.\-/]+/[\w.\-/]*|\$HOME[\w./\-]*)')
EMOJI = re.compile('[\U0001F000-\U0001FAFF☀-➿️]')
PASTED_LINE = re.compile(r'^\s*(\||#{1,6}\s|>|[-*+]\s|\d+[.)]\s|\{|\[)')
SENT_END = re.compile(r'(?<=[。！？；!?])|\n')


def cjk_count(s):
    return sum('一' <= c <= '鿿' or '㐀' <= c <= '䶿' for c in s)


def split_long(s):
    if cjk_count(s) <= MAX_CJK:
        return [s]
    out, cur = [], ''
    for piece in re.split(r'(?<=，)', s):
        if cur and cjk_count(cur + piece) > MAX_CJK:
            out.append(cur)
            cur = piece
        else:
            cur += piece
    if cur:
        out.append(cur)
    return out


def clean_sentence(s):
    s = EMOJI.sub('', s)
    s = re.sub(r'\s+', ' ', s).strip(' ，、:：-')
    return s


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'human_messages.jsonl'
    dst = sys.argv[2] if len(sys.argv) > 2 else 'candidates.jsonl'
    msgs = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    seen, out = set(), []
    stats = {'messages': len(msgs), 'skipped_long_msg': 0, 'skipped_pasted_lines': 0}
    for m in msgs:
        text = m['text']
        if len(text) > MAX_MSG:
            stats['skipped_long_msg'] += 1
            continue
        text = CODE_BLOCK.sub('\n', text)
        text = URL.sub(' ', text)
        text = EMAIL.sub(' ', text)
        text = PATH.sub(' ', text)
        text = text.replace('`', '')
        lines = []
        for line in text.split('\n'):
            if PASTED_LINE.match(line):
                stats['skipped_pasted_lines'] += 1
                continue
            lines.append(line)
        for raw in SENT_END.split('\n'.join(lines)):
            for s in split_long(raw):
                s = clean_sentence(s)
                n = cjk_count(s)
                if MIN_CJK <= n <= MAX_CJK and s not in seen:
                    seen.add(s)
                    out.append({'id': f'p{len(out) + 1:04d}', 'msg_uuid': m['msg_uuid'],
                                'conv_name': m['conv_name'], 'created_at': m['created_at'],
                                'text': s, 'cjk_len': n,
                                'has_latin': bool(re.search(r'[A-Za-z0-9]', s))})
    with open(dst, 'w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    stats['candidates'] = len(out)
    stats['with_latin'] = sum(r['has_latin'] for r in out)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
