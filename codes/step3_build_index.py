"""读取并校验索引构建所需的法条片段。"""
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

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
            if not line.strip():
                continue
            chunk = json.loads(line)
            missing = REQUIRED_FIELDS - chunk.keys()
            extra = chunk.keys() - REQUIRED_FIELDS
            if missing or extra:
                raise ValueError(f'第 {line_number} 行字段不匹配：缺少 {missing}，多余 {extra}')
            if not isinstance(chunk['chunk_id'], str) or not chunk['chunk_id']:
                raise ValueError(f'第 {line_number} 行 chunk_id 不能为空')
            if chunk['chunk_id'] in seen_ids:
                raise ValueError(f"重复的 chunk_id：{chunk['chunk_id']}")
            seen_ids.add(chunk['chunk_id'])
            chunks.append(chunk)
    if not chunks:
        raise ValueError('输入文件没有片段')
    return chunks


def es_request(url, method='GET', data=None, content_type='application/json'):
    request = Request(url, data=data, headers={'Content-Type': content_type}, method=method)
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Elasticsearch 请求失败（HTTP {exc.code}）：{detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'无法连接 Elasticsearch：{exc.reason}') from exc


def create_index(es_url, index_name):
    url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}"
    # 只在 Elasticsearch 明确返回索引已存在时复用，不吞掉其他错误。
    try:
        result = es_request(url, 'PUT', json.dumps(INDEX_MAPPING).encode('utf-8'))
    except RuntimeError as exc:
        if 'resource_already_exists_exception' not in str(exc):
            raise
        mapping = es_request(f'{url}/_mapping')
        properties = mapping[index_name]['mappings']['properties']
        for field, expected in INDEX_MAPPING['mappings']['properties'].items():
            actual = properties.get(field, {})
            for key, value in expected.items():
                if actual.get(key) != value:
                    raise ValueError(f'现有索引字段 {field}.{key} 不匹配：期望 {value}，实际 {actual.get(key)}')
        print(f'复用已有索引：{index_name}')
        return
    if not result.get('acknowledged'):
        raise RuntimeError(f'索引创建未获确认，请检查索引状态：{result}')
    print(f'索引已创建：{index_name}')


def write_embeddings(chunks, model, es_url, index_name, batch_size=8):
    bulk_url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}/_bulk"
    written = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [item['text'] for item in batch]
        for item, text in zip(batch, texts):
            count = len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False))
            if count > model.max_seq_length:
                raise ValueError(f"{item['article']} 有 {count} tokens，超过模型输入上限 {model.max_seq_length}")
        vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
        if len(vectors) != len(batch):
            raise ValueError('向量数量与输入数量不一致')
        lines = []
        for item, vector in zip(batch, vectors):
            values = [float(value) for value in vector]
            if len(values) != 1024 or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{item['article']} 的向量维度或数值无效")
            if not any(values):
                raise ValueError(f"{item['article']} 的向量为零向量")
            lines.append(json.dumps({'index': {'_id': item['chunk_id']}}, ensure_ascii=False))
            lines.append(json.dumps({**item, 'embedding': values}, ensure_ascii=False))
        payload = ('\n'.join(lines) + '\n').encode('utf-8')
        result = es_request(bulk_url, 'POST', payload, 'application/x-ndjson')
        if result.get('errors') or len(result.get('items', [])) != len(batch):
            failures = [item for item in result.get('items', [])
                        if item.get('index', {}).get('error')]
            raise RuntimeError(f'批量写入失败，已成功写入前 {written} 条；失败详情：{failures}')
        written += len(batch)
        print(f'已写入 {written}/{len(chunks)} 条')
    return written


# 路径相对于运行命令时的当前目录；根据服务器上的实际位置修改模型路径。
es_url = 'http://127.0.0.1:9200'
index = 'civil-code-test-v1'
model_path = '../models/bge-m3'

chunks = load_chunks(DEFAULT_INPUT)
try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise SystemExit('缺少依赖，请先安装：pip install sentence-transformers') from exc
model = SentenceTransformer(model_path, local_files_only=True)
create_index(es_url, index)
written = write_embeddings(chunks, model, es_url, index)
index_url = f"{es_url.rstrip('/')}/{quote(index, safe='')}"
es_request(f'{index_url}/_refresh', 'POST')
count = es_request(f'{index_url}/_count')['count']
print(f'本次写入 {written} 条；索引中共有 {count} 条文档')
if count != len(chunks):
    print('注意：索引文档总数与输入数量不同，索引可能包含之前运行留下的文档。')
