# -*- coding: utf-8 -*-
"""Part B 步驟 0：從 claude.ai 匯出的 conversations.json 取出「你自己打的訊息」。

只取 sender == "human" 的訊息裡 type == "text" 的內容區塊；
不取 Claude 的回覆、附件（attachments 的 extracted_content）、貼上的文件（document）、
圖片（image）與系統注入的區塊（injected_prompt_block）。
同一段文字因為編輯／重新產生而重複出現時，只保留第一次。

用法：python3 extract_human.py conversations.json  -> human_messages.jsonl
"""
import json, sys


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'conversations.json'
    dst = sys.argv[2] if len(sys.argv) > 2 else 'human_messages.jsonl'
    convs = json.load(open(src, encoding='utf-8'))
    seen, out, skipped_blocks = set(), [], 0
    for conv in convs:
        for msg in conv.get('chat_messages', []):
            if msg.get('sender') != 'human':
                continue
            parts = []
            for block in msg.get('content') or []:
                if block.get('type') == 'text' and block.get('text', '').strip():
                    parts.append(block['text'])
                else:
                    skipped_blocks += 1
            if not parts and not msg.get('content'):          # 舊格式只有 text 欄位
                parts = [msg.get('text', '')] if msg.get('text', '').strip() else []
            text = '\n'.join(parts).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            out.append({
                'conv_uuid': conv['uuid'],
                'conv_name': conv.get('name', ''),
                'msg_uuid': msg['uuid'],
                'created_at': msg.get('created_at', ''),
                'text': text,
            })
    out.sort(key=lambda r: r['created_at'])
    with open(dst, 'w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_human = sum(m.get('sender') == 'human' for c in convs for m in c.get('chat_messages', []))
    print(f'對話 {len(convs)} 個；你的訊息 {n_human} 則；去重後輸出 {len(out)} 則 -> {dst}')
    print(f'略過的非文字區塊（文件／圖片／系統注入）：{skipped_blocks} 個')


if __name__ == '__main__':
    main()
