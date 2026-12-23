"""加载并检查第一步生成的法律文本结构数据。"""
import json
import hashlib
import argparse
import os
import tempfile
from pathlib import Path

INPUT_PATH = 'data/parsed_info/civil_code_structure.jsonl'
REQUIRED_FIELDS = {'type', 'position', 'text', 'part', 'subpart', 'chapter', 'section', 'article'}
VALID_TYPES = {'编', '分编', '章', '节', '条', '附则'}


def load_structure(path: Path) -> list[dict]:
    records = []
    with open(path, 'r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f'{path} 第 {line_number} 行为空')
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path} 第 {line_number} 行不是有效 JSON：{exc.msg}') from exc
            if not isinstance(record, dict):
                raise ValueError(f'{path} 第 {line_number} 行必须是 JSON 对象')
            missing = REQUIRED_FIELDS - record.keys()
            if missing:
                raise ValueError(f'{path} 第 {line_number} 行缺少字段：{sorted(missing)}')
            if record['type'] not in VALID_TYPES:
                raise ValueError(f'{path} 第 {line_number} 行的类型无效：{record["type"]!r}')
            if type(record['position']) is not int or record['position'] < 1:
                raise ValueError(f'{path} 第 {line_number} 行的原始行号无效')
            if not isinstance(record['text'], str) or not record['text'].strip():
                raise ValueError(f'{path} 第 {line_number} 行的文本为空或类型无效')
            for field in ('part', 'subpart', 'chapter', 'section', 'article'):
                if record[field] is not None and not isinstance(record[field], str):
                    raise ValueError(f'{path} 第 {line_number} 行的 {field} 必须为字符串或 null')
            if record['type'] == '条' and not record['article']:
                raise ValueError(f'{path} 第 {line_number} 行的条文缺少条号')
            records.append(record)
    if not records:
        raise ValueError(f'{path} 没有结构记录')
    return records


structure = load_structure(INPUT_PATH)
print(f'已加载并检查 {len(structure)} 条结构记录：{INPUT_PATH}')

articles = [record for record in structure if record['type'] == '条']
if not articles:
    raise ValueError('结构数据中没有找到法条')
print(f'已筛选 {len(articles)} 条法条')




def build_baseline_chunks(articles: list[dict]) -> list[dict]:
    """每条完整法条生成一个检索片段。"""
    chunks = []
    seen_articles = set()
    for item in articles:
        article = item['article']
        if article in seen_articles:
            raise ValueError(f'条号重复，无法生成基线片段：{article}')
        seen_articles.add(article)
        # 以条号和文本生成稳定标识；文本变化会产生新的标识。
        identity = json.dumps([article, item['text']], ensure_ascii=False, separators=(',', ':'))
        article_id = 'civil-code-' + hashlib.sha256(identity.encode('utf-8')).hexdigest()
        chunks.append({
            'chunk_id': article_id + '-0',
            'article_id': article_id,
            'article': article,
            'chunk_index': 0,
            'chunk_count': 1,
            'part': item['part'],
            'subpart': item['subpart'],
            'chapter': item['chapter'],
            'section': item['section'],
            'text': item['text'],
            'source_line': item['position'],
        })
    return chunks


chunks = build_baseline_chunks(articles)
print(f'已生成 {len(chunks)} 个基线片段')

# 字符长度只用于初步观察；模型实际输入限制应使用对应 tokenizer 检查。
lengths = sorted(len(chunk['text']) for chunk in chunks)
print(f'字符数：最短 {lengths[0]}，中位数 {lengths[(len(lengths) - 1) // 2]}，'
      f'最长 {lengths[-1]}')
print('最长的 5 条法条：')
for chunk in sorted(chunks, key=lambda item: len(item['text']), reverse=True)[:5]:
    print(f"  {chunk['article']}：{len(chunk['text'])} 字符（原文件第 {chunk['source_line']} 行）")


def report_token_lengths(chunks, model_path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit('缺少 transformers，请先安装：pip install transformers') from exc
    # 只读取本地模型，避免运行脚本时意外下载。
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    counts = [(chunk, len(tokenizer.encode(chunk['text'], add_special_tokens=True, truncation=False)))
              for chunk in chunks]
    ordered = sorted(count for _, count in counts)
    print(f'token 数：最短 {ordered[0]}，中位数 {ordered[(len(ordered) - 1) // 2]}，最长 {ordered[-1]}')
    print('token 数最多的 5 条法条：')
    for chunk, count in sorted(counts, key=lambda item: item[1], reverse=True)[:5]:
        print(f"  {chunk['article']}：{count} tokens（原文件第 {chunk['source_line']} 行）")


def save_chunks(chunks, articles, output_path):
    """检查基线片段后写入 JSONL，成功后替换输出文件。"""
    if len(chunks) != len(articles):
        raise ValueError('片段数量与法条数量不一致')
    if len({chunk['chunk_id'] for chunk in chunks}) != len(chunks):
        raise ValueError('片段 ID 重复')
    for chunk, article in zip(chunks, articles):
        if chunk['text'] != article['text'] or chunk['article'] != article['article']:
            raise ValueError(f"片段与原法条不一致：{article['article']}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output_path.parent,
                                         delete=False, suffix='.tmp') as output:
            temporary_path = Path(output.name)
            for chunk in chunks:
                output.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f'已保存 {len(chunks)} 个基线片段：{output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='检查民法典片段长度')
    parser.add_argument('--tokenizer', default='data/chunks/civil_code_baseline.jsonl', help='本地 BGE-M3 tokenizer 目录；提供后统计实际 token 数')
    parser.add_argument('--output', default='data/chunks/civil_code_baseline.jsonl', help='基线片段输出路径')
    args = parser.parse_args()
    if args.tokenizer:
        report_token_lengths(chunks, args.tokenizer)
    save_chunks(chunks, articles, args.output)

