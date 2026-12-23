"""加载并检查第一步生成的法律文本结构数据。"""
import json
import hashlib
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

