"""读取并校验索引构建所需的法条片段。"""
import argparse
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from pathlib import Path

DEFAULT_INPUT = 'data/chunks/civil_code_baseline.jsonl'
REQUIRED_FIELDS = {
    'chunk_id', 'article_id', 'article', 'chunk_index', 'chunk_count',
    'part', 'subpart', 'chapter', 'section', 'text', 'source_line',
}

# BGE-M3 稠密向量为 1024 维；建立索引前需确认实际使用的模型与此一致。
INDEX_MAPPING = {
    'settings': {
        # 副本可以用于提高可用性，但副本不等于备份。单节点环境下即使设置副本，也无法把副本分配到同一个节点上。
        'number_of_shards': 1,  # 主分片数量。一个索引可以拆成多个分片存储和检索
        'number_of_replicas': 0}, # 每个主分片的副本数量
    'mappings': {
        'dynamic': 'strict', # 表示只允许写入 properties 中明确定义的字段。
        'properties': {
            'chunk_id': {'type': 'keyword'}, # 当前片段的标识
            'article_id': {'type': 'keyword'}, # 片段所属法条的标识
            'article': {'type': 'keyword'}, # 法条条号， keyword 适合精确匹配，不会将字段拆成词
            'chunk_index': {'type': 'integer'}, # 片段在所属法条中的顺序；当前约定从 0 开始
            'chunk_count': {'type': 'integer'}, # 所属法条总共拆分出的片段数
            'part': {'type': 'keyword'}, # 编
            'subpart': {'type': 'keyword'}, # 分编
            'chapter': {'type': 'keyword'}, # 章
            'section': {'type': 'keyword'}, # 节
            'text': {'type': 'text', 'analyzer': 'cjk'}, # text表示该字段用于全文检索，analyzer表示使用 Elasticsearch 内置的 CJK 分词器处理文本
            'source_line': {'type': 'integer'}, # 记录条文在原始文件中的起始行号，便于人工回查
            'embedding': {'type': 'dense_vector', 'dims': 1024, 'index': True, 'similarity': 'cosine'}, # 向量字段，dense_vector表示保存稠密向量，即一组浮点数。dim表示每个向量必须有 1024 个维度；对应计划使用的 BGE-M3 稠密向量。index true表示为向量建立可用于近似最近邻检索的索引。
        },
    },
}


def load_chunks(path):
    chunks = []
    seen_ids = set()
    with open(path, 'r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            chunk = json.loads(line)
            seen_ids.add(chunk['chunk_id'])
            chunks.append(chunk)
    return chunks

def create_index(es_url, index_name):
    url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}"
    request = Request(url, data=json.dumps(INDEX_MAPPING).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='PUT')
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'创建索引失败（HTTP {exc.code}）：{detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'无法连接 Elasticsearch：{exc.reason}') from exc
    if not result.get('acknowledged'):
        raise RuntimeError(f'索引创建未获确认，请检查索引状态：{result}')
    print(f'索引已创建：{index_name}')

def test_embeddings(chunks, model_path):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit('缺少依赖，请先安装：pip install sentence-transformers') from exc
    model = SentenceTransformer(model_path, local_files_only=True)
    texts = [item['text'] for item in chunks]
    for item, text in zip(chunks, texts):
        count = len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False))
        if count > model.max_seq_length:
            raise ValueError(f"{item['article']} 有 {count} tokens, 超过模型输入上限 {model.max_seq_length}")
    vectors = model.encode(texts, batch_size=8, normalize_embeddings=True)
    if len(vectors) != len(chunks):
        raise ValueError('向量数量与输入数量不一致')
    for item, vector in zip(chunks, vectors):
        if len(vector) != 1024 or not all(math.isfinite(float(value)) for value in vector):
            raise ValueError(f"{item['article']} 的向量维度或数值无效")
        if not any(float(value) != 0 for value in vector):
            raise ValueError(f"{item['article']} 的向量为零向量")
        print(f"{item['article']}：{len(vector)} 维")
    print(f'已验证 {len(chunks)} 个向量；尚未写入 Elasticsearch')


es_url = 'http://127.0.0.1:9200'
index = 'civil-code-test-v1'
create_index(es_url, index)
chunks = load_chunks(DEFAULT_INPUT)
model = '../models/bge-m3-tokenizer'
test_embeddings(chunks, model)