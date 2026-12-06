# -*- coding: utf-8 -*-
"""Part A 步驟 1+2：
  1. 移除來自 *_error.txt 的句子（學習者寫錯的原句）
  2. 修正注音：台灣讀音、大陸式輕聲、破音字依前後文判斷；再由注音重新產生 keys
     另外把全形英數轉成半形（使用者實際打字時會是半形）

用法（在 data/v2/ 裡）：
  python3 build_v2.py ../eval_sighan200.jsonl
輸出：
  eval_v2.jsonl        修正後的資料（保留原本欄位，另加 zhuyin_list / needs_review）
  changes_review.tsv   每一個被改動的音節，needs_review=Y 的請人工確認

注意：這是「針對已知錯誤的規則修正」，不是完整的台灣讀音詞庫查表。
修完後請重跑 baseline：若「正解不在候選清單（missing）」幾乎歸零，表示讀音大致正確；
剩下的 missing 就是規則沒涵蓋到的讀音錯誤。
"""
import json, re, sys, unicodedata

DACHEN = {'ㄅ':'1','ㄆ':'q','ㄇ':'a','ㄈ':'z','ㄉ':'2','ㄊ':'w','ㄋ':'s','ㄌ':'x','ㄍ':'e','ㄎ':'d','ㄏ':'c',
          'ㄐ':'r','ㄑ':'f','ㄒ':'v','ㄓ':'5','ㄔ':'t','ㄕ':'g','ㄖ':'b','ㄗ':'y','ㄘ':'h','ㄙ':'n',
          'ㄧ':'u','ㄨ':'j','ㄩ':'m','ㄚ':'8','ㄛ':'i','ㄜ':'k','ㄝ':',','ㄞ':'9','ㄟ':'o','ㄠ':'l','ㄡ':'.',
          'ㄢ':'0','ㄣ':'p','ㄤ':';','ㄥ':'/','ㄦ':'-','ˊ':'6','ˇ':'3','ˋ':'4','˙':'7'}
KEY2ZY = {v: k for k, v in DACHEN.items()}


def is_cjk(c):
    return '㐀' <= c <= '鿿' or '豈' <= c <= '﫿'


def parse_keys(keys):
    """把 keys 拆成 tokens：('syl', 注音) 或 ('lit', 原樣字串)，順序不變。"""
    toks = []
    for part in re.split(r'(`[^`]*`)', keys):
        if not part:
            continue
        if part.startswith('`'):
            toks.append(('lit', part[1:-1]))
            continue
        cur = ''
        for ch in part:
            if ch == ' ':
                toks.append(('syl', cur))
                cur = ''
            else:
                cur += KEY2ZY[ch]
                if ch in '6347':
                    toks.append(('syl', cur))
                    cur = ''
        if cur:
            raise ValueError('音節沒有結尾（缺聲調或空白）: ' + keys)
    return toks


def syl_to_keys(s):
    k = ''.join(DACHEN[c] for c in s)
    return k if s[-1] in 'ˊˇˋ˙' else k + ' '


# ---------- 規則 ----------
# 無條件改成台灣讀音（原資料是大陸讀音）
TW = {'息':'ㄒㄧˊ','惜':'ㄒㄧˊ','期':'ㄑㄧˊ','突':'ㄊㄨˊ','識':'ㄕˋ','夾':'ㄐㄧㄚˊ','質':'ㄓˊ','誰':'ㄕㄟˊ',
      '盡':'ㄐㄧㄣˋ','檔':'ㄉㄤˇ','擊':'ㄐㄧˊ','績':'ㄐㄧ','跡':'ㄐㄧ','寂':'ㄐㄧˊ','微':'ㄨㄟˊ',
      '危':'ㄨㄟˊ','企':'ㄑㄧˋ','研':'ㄧㄢˊ','頻':'ㄆㄧㄣˊ','播':'ㄅㄛˋ','俱':'ㄐㄩˋ','綜':'ㄗㄨㄥˋ',
      '液':'ㄧˋ','昔':'ㄒㄧˊ','夕':'ㄒㄧ','癌':'ㄞˊ','垃':'ㄌㄜˋ','圾':'ㄙㄜˋ','似':'ㄙˋ'}

# 大陸式輕聲 → 台灣讀音（libchewing 不認得這些輕聲，會把字吃掉）
NEUTRAL_FIX = {('宜', 'ㄧ˙'): 'ㄧˊ', ('思', 'ㄙ˙'): 'ㄙ', ('不', 'ㄅㄨ˙'): 'ㄅㄨˋ'}


def ctx_rule(t, i):
    """依前後文判斷破音字。回傳 (讀音, 規則名, 是否需人工確認)；不處理則回傳 None。"""
    c = t[i]
    # 句首／句尾用 '\0' 而不是空字串：'' in '任何字串' 永遠是 True，會誤判
    p = t[i - 1] if i > 0 else '\0'
    pp = t[i - 2:i] if i > 1 else '\0'
    n = t[i + 1] if i + 1 < len(t) else '\0'
    tri = t[i - 1:i + 2] if i > 0 else ''

    if c == '得':
        if tri in ('不得不', '不得了') or p in '難獲取只' or n in '罪知獎分':
            return 'ㄉㄜˊ', '得:動詞', False
        if n == '到':
            return 'ㄉㄜˊ', '得到（若是補語如「買得到」應為ㄉㄜ˙）', True
        return 'ㄉㄜ˙', '得:助詞', False
    if c == '地':
        if pp in ('適當', '相當', '恰當', '妥當'):
            return 'ㄉㄜ˙', '地:副詞', False
        if n in '方步區球點鐵圖址下震板毯位' or p in '土各當本場天大陸基草園盆':
            return 'ㄉㄧˋ', '地:名詞', False
        return 'ㄉㄜ˙', '地:副詞', True
    if c == '著':
        if n in '名作' or p == '顯':
            return 'ㄓㄨˋ', '著:著名', False
        if p == '睡' or n in '急火涼迷':
            return 'ㄓㄠˊ', '著:ㄓㄠˊ', False
        return 'ㄓㄜ˙', '著:助詞', False
    if c == '為':
        if p in '認以成作稱視淪' or n in '主止難':
            return 'ㄨㄟˊ', '為:ㄨㄟˊ', False
        return None
    if c == '了':
        if n == '解' or (n == '不' and t[i + 2:i + 3] == '起') or p == '不' or pp == '不得':
            return 'ㄌㄧㄠˇ', '了:ㄌㄧㄠˇ', False
        return None
    if c == '處':
        if n in '理分置罰' or p == '相':
            return 'ㄔㄨˇ', '處:ㄔㄨˇ', False
        return None
    if c == '長':
        if (p + c) in ('成長', '生長', '校長', '家長', '部長', '市長', '院長', '組長', '班長', '首長',
                       '店長', '隊長', '社長', '學長', '議長', '事長') or n in '大輩官':
            return 'ㄓㄤˇ', '長:ㄓㄤˇ', False
        return 'ㄔㄤˊ', '長:ㄔㄤˊ', True
    if c == '差':
        return ('ㄔㄚ', '差:ㄔㄚ', False) if n in '不別異距' else None
    if c == '當':
        return ('ㄉㄤˋ', '當:ㄉㄤˋ', False) if (p in '適恰妥上' or n in '成作做') else None
    if c == '應':
        return ('ㄧㄥˋ', '應:ㄧㄥˋ', False) if (p in '對反回答適效供響呼' or n in '用徵付酬') else None
    if c == '教':
        return ('ㄐㄧㄠ', '教:動詞', False) if n in '了我你他她們書過完會' else None
    if c == '相':
        return ('ㄒㄧㄤˋ', '相:ㄒㄧㄤˋ', False) if (p in '照真首長' or n in '聲機片簿貌') else None
    if c == '行':
        return ('ㄏㄤˊ', '行:ㄏㄤˊ', False) if (p in '銀同內外' or n in '業列情') else None
    if c == '樂':
        return ('ㄩㄝˋ', '樂:ㄩㄝˋ', False) if (p == '音' or n in '器團隊曲') else None
    if c == '還':
        return ('ㄏㄨㄢˊ', '還:ㄏㄨㄢˊ', False) if n in '錢給書債原' else None
    if c == '覺':
        return ('ㄐㄧㄠˋ', '覺:睡覺', False) if p == '睡' else None
    if c == '少':
        return ('ㄕㄠˋ', '少:ㄕㄠˋ', False) if n in '年女爺婦' else None
    if c == '假':
        return ('ㄐㄧㄚˇ', '假:ㄐㄧㄚˇ', False) if (n in '如設使裝的' or p == '真') else None
    if c == '間':
        return ('ㄐㄧㄢˋ', '間:ㄐㄧㄢˋ', False) if n in '接斷隔諜' else None
    if c == '好':
        return ('ㄏㄠˋ', '好:ㄏㄠˋ', False) if (p == '愛' or n in '奇客學') else None
    if c == '更':
        return ('ㄍㄥ', '更:ㄍㄥ', False) if n in '新換改正衣' else None
    if c == '難':
        return ('ㄋㄢˋ', '難:ㄋㄢˋ', False) if (p in '災苦遇患' or n == '民') else None
    if c == '種':
        return ('ㄓㄨㄥˋ', '種:ㄓㄨㄥˋ', False) if (n in '田花樹菜植' or p in '播耕') else None
    if c == '傳':
        return ('ㄓㄨㄢˋ', '傳:ㄓㄨㄢˋ', False) if p in '自經列' else None
    if c == '似':
        return ('ㄕˋ', '似的', False) if n == '的' else None
    if c == '伺':
        return ('ㄘˋ', '伺候', False) if n == '候' else ('ㄙˋ', '伺:台灣讀音', False)
    return None


def fullwidth_to_half(s):
    return ''.join(unicodedata.normalize('NFKC', ch) if ('！' <= ch <= '～' and ch.isalnum()) else ch
                   for ch in s)


def process(row, changes):
    toks = parse_keys(row['keys'])
    text = row['text']
    cjk_pos = [i for i, c in enumerate(text) if is_cjk(c)]
    syl_idx = [k for k, tk in enumerate(toks) if tk[0] == 'syl']
    if len(cjk_pos) != len(syl_idx):
        raise ValueError(f"{row['id']}: 中文字數 {len(cjk_pos)} ≠ 音節數 {len(syl_idx)}")
    review = False
    for pos, k in zip(cjk_pos, syl_idx):
        c, old = text[pos], toks[k][1]
        new, rule, rv = old, None, False
        if c in TW:
            new, rule = TW[c], '台灣讀音'
        if (c, old) in NEUTRAL_FIX:
            new, rule = NEUTRAL_FIX[(c, old)], '輕聲'
        r = ctx_rule(text, pos)
        if r:
            new, rule, rv = r
        if new != old:
            toks[k] = ('syl', new)
            changes.append((row['id'], pos, c, text[max(0, pos - 3):pos + 4], old, new, rule, 'Y' if rv else ''))
            review = review or rv

    text2 = fullwidth_to_half(text)
    toks = [('lit', fullwidth_to_half(v)) if ty == 'lit' else (ty, v) for ty, v in toks]
    out = dict(row)
    out['text'] = text2
    out['zhuyin_list'] = [v if ty == 'syl' else f'`{v}`' for ty, v in toks]
    out['zhuyin'] = ' '.join(out['zhuyin_list'])   # 保留舊格式相容；英文片段內有空白時請改用 zhuyin_list
    out['keys'] = ''.join(f'`{v}`' if ty == 'lit' else syl_to_keys(v) for ty, v in toks)
    out['needs_review'] = review
    if text2 != text:
        out['note'] = '全形英數已轉半形'
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else '../eval_sighan200.jsonl'
    rows = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    kept = [r for r in rows if '_error' not in r.get('source', '')]
    changes, out = [], []
    for r in kept:
        o = process(r, changes)
        back = [v if ty == 'syl' else f'`{v}`' for ty, v in parse_keys(o['keys'])]
        assert back == o['zhuyin_list'], o['id']          # keys 與注音一致性自我檢查
        out.append(o)
    with open('eval_v2.jsonl', 'w', encoding='utf-8') as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')
    with open('changes_review.tsv', 'w', encoding='utf-8') as f:
        f.write('id\tpos\tchar\tcontext\told\tnew\trule\tneeds_review\n')
        for c in changes:
            f.write('\t'.join(map(str, c)) + '\n')
    print(f'輸入 {len(rows)} 句；移除 *_error {len(rows) - len(kept)} 句；保留 {len(out)} 句')
    print(f'修正音節 {len(changes)} 個；含需人工確認音節的句子 {sum(o["needs_review"] for o in out)} 句')


if __name__ == '__main__':
    main()
