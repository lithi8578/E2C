# -*- coding: utf-8 -*-
"""Part A 步驟 3：評分時把「光看讀音分不出來」的字視為等價。

用法：
    from metrics import char_accuracy, chars_equal
    acc = char_accuracy(pairs)                 # pairs = [(gold, pred), ...]
    print(acc['strict'], acc['lenient'])

strict  = 逐字完全相同才算對（原本的算法）
lenient = 他/她/它/牠/祂、你/妳 互換也算對；其餘仍需完全相同
兩個都回報，就能看出差距有多少來自代名詞。
"""

EQUIV_GROUPS = ['他她它牠祂', '你妳']
_CANON = {c: g[0] for g in EQUIV_GROUPS for c in g}


def canon(c):
    return _CANON.get(c, c)


def chars_equal(a, b, lenient=True):
    return canon(a) == canon(b) if lenient else a == b


def char_accuracy(pairs):
    """pairs: [(gold, pred), ...]。長度不同的句子計入 length_mismatch，且整句算錯。"""
    total = strict = lenient = mismatch = exact_s = exact_l = 0
    for gold, pred in pairs:
        total += len(gold)
        if len(gold) != len(pred):
            mismatch += 1
            continue
        s = sum(g == p for g, p in zip(gold, pred))
        l = sum(chars_equal(g, p) for g, p in zip(gold, pred))
        strict += s
        lenient += l
        exact_s += s == len(gold)
        exact_l += l == len(gold)
    n = len(pairs) or 1
    return {
        'strict': strict / total if total else 0.0,
        'lenient': lenient / total if total else 0.0,
        'sentence_exact_strict': exact_s / n,
        'sentence_exact_lenient': exact_l / n,
        'length_mismatch': mismatch,
    }


if __name__ == '__main__':
    demo = [('她很客氣，還會說英文', '他很客氣，還會說英文'),
            ('我再確認一次', '我在確認一次')]
    print(char_accuracy(demo))
