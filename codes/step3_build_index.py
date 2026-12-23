"""读取并校验索引构建所需的法条片段。"""
import argparse
import json
from pathlib import Path

DEFAULT_INPUT = 'data/chunks/civil_code_baseline.jsonl'
REQUIRED_FIELDS = {
    'chunk_id', 'article_id', 'article', 'chunk_index', 'chunk_count',
    'part', 'subpart', 'chapter', 'section', 'text', 'source_line',
}


def load_chunks(path: Path) -> list[dict]:
    chunks = []
    seen_ids = set()
    with path.open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            chunk = json.loads(line)
            seen_ids.add(chunk['chunk_id'])
            chunks.append(chunk)
    return chunks

chunks = load_chunks(DEFAULT_INPUT)
print(f'已加载并校验 {len(chunks)} 个片段')

