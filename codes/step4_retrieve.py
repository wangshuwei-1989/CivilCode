"""检索民法典片段。"""
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def retrieve_article(es_url, index_name, article):
    """查询 article 字段，返回匹配的片段及匹配总数。"""
    url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}/_search"
    # Elasticsearch 的查询请求体，稍后会转换为 JSON 发送。
    query = {
        'query': {'term': {'article': article}},  # article 是 keyword 字段，term 按完整条号精确匹配
        'size': 100,  # 最多返回 100 个匹配片段，并非最多只统计 100 个
        'track_total_hits': True,  # 统计全部匹配结果，便于发现结果是否超过返回数量
        'sort': [{'chunk_index': 'asc'}],  # 同一条法条的片段按原有顺序排列
        '_source': {'excludes': ['embedding']},  # 返回文档字段时排除较长的向量
    }
    # 构造 HTTP 请求；此时还没有发送，后面的 urlopen 才会发出请求。
    request = Request(
        url,  # 当前索引的 _search 接口地址
        data=json.dumps(query, ensure_ascii=False).encode('utf-8'),  # 字典转 JSON 字符串，再编码为字节
        headers={'Content-Type': 'application/json'},  # 告诉 Elasticsearch 请求体是 JSON
        method='POST',  # 使用 POST 方法发送查询
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'检索失败（HTTP {exc.code}）：{detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'无法连接 Elasticsearch：{exc.reason}') from exc

    hits = result['hits']
    return [hit['_source'] for hit in hits['hits']], hits['total']['value']


def retrieve_bm25(es_url, index_name, question, size=5):
    """对法条正文进行全文检索，返回片段和相关性分数。"""
    if not question.strip():
        raise ValueError('检索问题不能为空')
    if size < 1:
        raise ValueError('返回结果数量必须大于 0')

    url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}/_search"
    query = {
        # match 会使用 text 字段配置的分词器处理问题，再检索匹配的文本。
        'query': {'match': {'text': question}},
        'size': size,  # 返回相关性最高的若干条结果
        '_source': {'excludes': ['embedding']},  # 全文检索不需要返回向量
    }
    request = Request(
        url,
        data=json.dumps(query, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'全文检索失败（HTTP {exc.code}）：{detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'无法连接 Elasticsearch：{exc.reason}') from exc

    # _score 是 Elasticsearch 的相关性分数，结果默认按分数从高到低排列。
    return [{'score': hit['_score'], 'chunk': hit['_source']}
            for hit in result['hits']['hits']]


def retrieve_vector(es_url, index_name, question, model, size=5):
    """用 BGE-M3 将问题向量化，再检索语义相近的片段。"""
    if not question.strip():
        raise ValueError('检索问题不能为空')
    if not 1 <= size <= 10000:
        raise ValueError('返回结果数量必须在 1 到 10000 之间')

    # 与建索引时使用同一个模型及归一化方式，避免查询和文档向量不一致。
    token_count = len(model.tokenizer.encode(question, add_special_tokens=True, truncation=False))
    if token_count > model.max_seq_length:
        raise ValueError(f'问题有 {token_count} tokens，超过模型输入上限 {model.max_seq_length}')
    vector = [float(value) for value in model.encode(question, normalize_embeddings=True)]
    if len(vector) != 1024 or not all(math.isfinite(value) for value in vector) or not any(vector):
        raise ValueError('问题向量维度或数值无效')

    url = f"{es_url.rstrip('/')}/{quote(index_name, safe='')}/_search"
    query = {
        'knn': {
            'field': 'embedding',  # Step 3 保存的文档向量字段
            'query_vector': vector,  # 当前问题的向量
            'k': size,  # 希望返回的最近邻数量
            'num_candidates': max(100, size),  # 每个分片考虑的近似检索候选数
        },
        'size': size,
        '_source': {'excludes': ['embedding']},  # 不需要将文档向量返回给用户
    }
    request = Request(
        url,
        data=json.dumps(query, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'向量检索失败（HTTP {exc.code}）：{detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'无法连接 Elasticsearch：{exc.reason}') from exc

    return [{'score': hit['_score'], 'chunk': hit['_source']}
            for hit in result['hits']['hits']]




def fuse_rrf(bm25_results, vector_results, k=60, size=5):
    """按两路检索的排名融合结果，并保留各路排名与原始分数。"""
    if k < 0 or size < 1:
        raise ValueError('k 不能小于 0，返回结果数量必须大于 0')
    fused = {}
    for source, results in (('bm25', bm25_results), ('vector', vector_results)):
        seen_ids = set()
        for rank, result in enumerate(results, 1):
            chunk = result['chunk']
            chunk_id = chunk['chunk_id']
            if chunk_id in seen_ids:
                raise ValueError(f'{source} 检索结果中有重复的 chunk_id：{chunk_id}')
            seen_ids.add(chunk_id)
            if chunk_id not in fused:
                fused[chunk_id] = {'chunk': chunk, 'rrf_score': 0.0, 'sources': {}}
            # 每路贡献 1 / (k + 排名)；未出现在该路的片段不加分。
            fused[chunk_id]['rrf_score'] += 1 / (k + rank)
            fused[chunk_id]['sources'][source] = {'rank': rank, 'score': result['score']}
    # 分数相同时用 chunk_id 保证顺序稳定。
    return sorted(fused.values(), key=lambda item: (-item['rrf_score'], item['chunk']['chunk_id']))[:size]


def rerank_results(question, candidates, reranker, size=5):
    """对 RRF 候选逐一评分，保留原来的排名和召回信息。"""
    if not question.strip() or size < 1:
        raise ValueError('问题不能为空，返回结果数量必须大于 0')
    if not candidates:
        return []
    pairs = [(question, item['chunk']['text']) for item in candidates]
    # 避免长法条被模型静默截断，导致重排序时遗漏重要内容。
    for item, pair in zip(candidates, pairs):
        token_count = len(reranker.tokenizer.encode(*pair, add_special_tokens=True, truncation=False))
        if token_count > reranker.max_length:
            raise ValueError(f"{item['chunk']['article']} 与问题共有 {token_count} tokens，超过重排序模型上限 {reranker.max_length}")
    scores = reranker.predict(pairs, batch_size=8, show_progress_bar=False)
    if len(scores) != len(candidates):
        raise ValueError('重排序分数数量与候选数量不一致')
    ranked = []
    for rank, (item, score) in enumerate(zip(candidates, scores), 1):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f"{item['chunk']['article']} 的重排序分数无效")
        ranked.append({**item, 'rrf_rank': rank, 'rerank_score': score})
    return sorted(ranked, key=lambda item: (-item['rerank_score'], item['rrf_rank']))[:size]




es_url = 'http://127.0.0.1:9200'
index = 'civil-code-test-v1'
article = '第一百八十八条'



chunks, total = retrieve_article(es_url, index, article)
if not chunks:
    print(f'未找到条号：{article}')
else:
    print(f'找到 {total} 个片段：')
    for chunk in chunks:
        print(f"\n条号：{chunk['article']}，片段：{chunk['chunk_index'] + 1}/{chunk['chunk_count']}")
        print(f"层级：{' / '.join(chunk[field] for field in ('part', 'subpart', 'chapter', 'section') if chunk.get(field))}")
        print(f"原文件起始行：{chunk['source_line']}")
        print(f"原文：{chunk['text']}")

    if total > len(chunks):
        print(f'仅显示前 {len(chunks)} 个片段。')



# 输入自然语言问题，通过 BM25 查询相关法条。
question = '诉讼时效是多久'
results = retrieve_bm25(es_url, index, question, size=20)
print(f'\n全文检索问题：{question}')
if not results:
    print('未找到匹配的法条片段。')
else:
    for rank, result in enumerate(results, 1):
        chunk = result['chunk']
        print(f"\n第 {rank} 条结果：{chunk['article']}，相关性分数：{result['score']:.4f}")
        print(f"片段：{chunk['chunk_index'] + 1}/{chunk['chunk_count']}，原文件起始行：{chunk['source_line']}")
        print(f"原文：{chunk['text']}")


# 模型路径需与 Step 3 的模型一致；相对路径基于运行时的当前目录。
model_path = '../models/bge-m3'
try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise SystemExit('缺少依赖，请先安装：pip install sentence-transformers') from exc
model = SentenceTransformer(model_path, local_files_only=True)
vector_results = retrieve_vector(es_url, index, question, model, size=20)
print(f'\n向量检索问题：{question}')
if not vector_results:
    print('未找到匹配的法条片段。')
else:
    for rank, result in enumerate(vector_results, 1):
        chunk = result['chunk']
        print(f"\n第 {rank} 条结果：{chunk['article']}，相关性分数：{result['score']:.4f}")
        print(f"片段：{chunk['chunk_index'] + 1}/{chunk['chunk_count']}，原文件起始行：{chunk['source_line']}")
        print(f"原文：{chunk['text']}")



# 使用同一个问题的两路结果进行融合，不重新发送检索请求。
fused_results = fuse_rrf(results, vector_results, k=60, size=20)
print(f'\nRRF 融合检索问题：{question}')
if not fused_results:
    print('未找到匹配的法条片段。')
else:
    for rank, result in enumerate(fused_results, 1):
        chunk = result['chunk']
        print(f"\n第 {rank} 条结果：{chunk['article']}，RRF 分数：{result['rrf_score']:.6f}")
        for source, detail in result['sources'].items():
            print(f"  {source} 排名：{detail['rank']}，原始分数：{detail['score']:.4f}")
        print(f"片段：{chunk['chunk_index'] + 1}/{chunk['chunk_count']}，原文件起始行：{chunk['source_line']}")
        print(f"原文：{chunk['text']}")



# 加载本地重排序模型，对 RRF 的候选重新排序。
if fused_results:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit('缺少依赖，请先安装：pip install sentence-transformers') from exc
    reranker_path = '../models/bge-reranker-v2-m3'
    reranker = CrossEncoder(reranker_path, max_length=512, local_files_only=True)
    reranked_results = rerank_results(question, fused_results, reranker, size=5)
    print(f'\n重排序问题：{question}')
    for rank, result in enumerate(reranked_results, 1):
        chunk = result['chunk']
        print(f"\n第 {rank} 条结果：{chunk['article']}，重排序分数：{result['rerank_score']:.4f}")
        print(f"RRF 排名：{result['rrf_rank']}，RRF 分数：{result['rrf_score']:.6f}")
        for source, detail in result['sources'].items():
            print(f"  {source} 排名：{detail['rank']}，原始分数：{detail['score']:.4f}")
        print(f"片段：{chunk['chunk_index'] + 1}/{chunk['chunk_count']}，原文件起始行：{chunk['source_line']}")
        print(f"原文：{chunk['text']}")

