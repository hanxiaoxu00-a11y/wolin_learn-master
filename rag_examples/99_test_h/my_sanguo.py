# =============================================================================
# 三国演义 — 文档切片 + 存入 Milvus（为 RAG 做准备）
# =============================================================================
# 流程：
#   1. 读取《三国演义》txt
#   2. 按“回”切成章节
#   3. 每回再按固定长度切片（带重叠，避免一句话被切断后丢失上下文）
#   4. 调用阿里云 text-embedding-v4 把每个切片转成 1024 维向量（结果会缓存到本地，避免重复花 token）
#   5. 写入 Milvus 集合 new_three_kingdoms，可在 Attu 里直接查看
#   6. 提问：问题转向量 → 在 Milvus 里检索相似切片 → 交给 qwen-plus 根据原文回答
#
# 运行：
#   交互提问：python my_sanguo.py
#   单次提问：python -m my_sanguo.py 诸葛亮是怎么死的
#   重建向量库：python my_sanguo.py --rebuild
#   （集合不存在时才建库；已存在就直接提问，不会重复调用 embedding）
# =============================================================================

import os
import re
import sys
import json
import hashlib
import logging

# 静音 pymilvus 内部日志，避免 flush 等非致命告警刷屏
logging.getLogger("pymilvus").setLevel(logging.CRITICAL)

from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient, DataType

# 让脚本能 import 上一级目录的 milvus_config.py
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from milvus_config import MILVUS_URI

load_dotenv()

# ----------------------------- 配置 -----------------------------------------
BOOK_PATH = r"C:\Users\Windows\Desktop\hxx\99999_others\《三国演义》.txt"
COLLECTION_NAME = "new_three_kingdoms"   # Attu 里看到的集合名
CHUNK_SIZE = 500                     # 每个切片最多多少字
OVERLAP = 50                         # 相邻切片重叠多少字
EMBEDDING_MODEL = "text-embedding-v4"
DIMENSION = 1024
BATCH_SIZE = 10                      # text-embedding-v4 每次最多 10 条
TOP_K = 5                            # 每次检索取最相似的几个切片
LLM_MODEL = "qwen-plus"              # 用来根据原文生成回答的大模型

# 向量缓存文件：切片/模型/维度不变时直接复用，不再调用 embedding
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          f"vector_cache_{COLLECTION_NAME}.json")


# ----------------------------- 第 1 步：读取并按“回”切章节 -------------------
def load_chapters(path):
    """返回 [(章节标题, 章节正文), ...]"""
    with open(path, encoding="utf-8") as f:
        text = f.read()

    # 只要“正文”之后的部分，去掉网站声明、简介
    text = text.split("========正文========", 1)[-1]

    # 去掉 HTML 标签 <p> </p >，把段落变成换行
    text = text.replace("</p >", "\n").replace("<p>", "")

    # 用“第X回 ……”这一行作为分隔，例如：第一回 宴桃园豪杰三结义,斩黄巾英雄首立功
    parts = re.split(r"\n?(第[一二三四五六七八九十百零]+回[^\n]*)\n", text)
    # re.split 带括号会保留分隔符：['', 标题1, 正文1, 标题2, 正文2, ...]
    chapters = []
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = re.sub(r"\s+", "", parts[i + 1])   # 去掉多余空白、换行
        if len(body) < 50:   # 原文第四十五回标题重复出现了一次，正文为空，跳过
            continue
        chapters.append((title, body))
    return chapters


# ----------------------------- 第 2 步：章节内固定长度切片 --------------------
def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """每 chunk_size 字切一段，下一段往回退 overlap 字"""
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def make_chunks(chapters):
    """把所有章节切片，返回字典列表，每条带上所属章节信息"""
    records = []
    for chapter_no, (title, body) in enumerate(chapters, start=1):
        for idx, piece in enumerate(split_text(body)):
            records.append({
                "chapter_no": chapter_no,   # 第几回（数字，方便过滤）
                "chapter": title,           # 回目标题
                "chunk_index": idx,         # 本回第几个切片
                "text": piece,              # 切片内容
            })
    return records


# ----------------------------- 第 3 步：文本转向量 ---------------------------
def embed(texts):
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL, input=batch, dimensions=DIMENSION
        )
        vectors.extend(item.embedding for item in resp.data)
        if len(texts) > 1:   # 只有建库时才打印进度，提问时不打印
            print(f"  向量化进度：{min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return vectors


def cache_key(records):
    """切片内容 / 模型 / 维度任一变化，指纹就变，缓存自动失效"""
    h = hashlib.md5()
    h.update(f"{EMBEDDING_MODEL}|{DIMENSION}|{len(records)}".encode("utf-8"))
    for r in records:
        h.update(r["text"].encode("utf-8"))
    return h.hexdigest()


def load_vector_cache(records):
    """有缓存直接读，没有才调 API 并把结果写回缓存"""
    key = cache_key(records)

    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
            if cache.get("key") == key and len(cache.get("vectors", [])) == len(records):
                print(f"读取向量缓存，跳过 embedding 调用：{CACHE_PATH}")
                return cache["vectors"]
            print("切片/模型已变化，缓存失效，重新向量化")
        except (json.JSONDecodeError, OSError) as e:
            print(f"缓存读取失败（{e}），重新向量化")

    print("开始向量化...")
    vectors = embed([r["text"] for r in records])

    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump({"key": key, "vectors": vectors}, f)
        print(f"向量缓存已保存：{CACHE_PATH}")
    except OSError as e:
        print(f"缓存写入失败（{e}），不影响本次运行")

    return vectors


# ----------------------------- 第 4 步：建集合并写入 Milvus -------------------
def create_collection(client):
    if client.has_collection(COLLECTION_NAME):
        print(f"集合 {COLLECTION_NAME} 已存在，先删除重建")
        client.drop_collection(COLLECTION_NAME)

    schema = client.create_schema(auto_id=True, description="三国演义切片")
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("chapter_no", DataType.INT64)
    schema.add_field("chapter", DataType.VARCHAR, max_length=512)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)  # 按字节算，中文 1 字 3 字节
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSION)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

    client.create_collection(COLLECTION_NAME, schema=schema, index_params=index_params)
    print(f"已创建集合 {COLLECTION_NAME}")


def build_database(client):
    """切片 + 向量化 + 写入 Milvus（只需要做一次）"""
    # 1. 切章节
    chapters = load_chapters(BOOK_PATH)
    print(f"共切出 {len(chapters)} 回")

    # 2. 切片
    records = make_chunks(chapters)
    print(f"共切出 {len(records)} 个切片，示例：")
    print(f"  [{records[0]['chapter']}] {records[0]['text'][:60]}...")

    # 3. 向量化（优先读本地缓存）
    vectors = load_vector_cache(records)
    for r, v in zip(records, vectors):
        r["vector"] = v

    # 4. 写入 Milvus
    create_collection(client)
    for i in range(0, len(records), 200):
        client.insert(COLLECTION_NAME, records[i:i + 200])
    client.load_collection(COLLECTION_NAME)
    print(f"写入完成，共 {len(records)} 条，可在 Attu 中查看集合 {COLLECTION_NAME}")


# ----------------------------- 第 5 步：检索（RAG 的 R） ----------------------
def expand_hits(client, hits, window=2):
    """把命中块前后各 window 块一起取回。
    window 传一个很大的数（如 9999）就相当于把整回取回。
    返回结果按相似度倒序，命中的块排在最前面。
    """
    # 命中块的分数表，用于排序
    anchor_score = {(h["chapter_no"], h["chunk_index"]): h["score"] for h in hits}

    # 按回目收集需要的块范围
    need = {}
    for h in hits:
        no = h["chapter_no"]
        idx = h["chunk_index"]
        lo, hi = need.get(no, (idx, idx))
        need[no] = (min(lo, idx - window), max(hi, idx + window))

    expanded = []
    for no, (lo, hi) in need.items():
        expr = f"chapter_no == {no} and chunk_index >= {max(lo, 0)} and chunk_index <= {hi}"
        rows = client.query(
            COLLECTION_NAME,
            filter=expr,
            output_fields=["chapter_no", "chapter", "chunk_index", "text"],
        )
        expanded.extend(rows)

    # 按相似度倒序：命中的块在前（分数高的优先），补充块在后
    expanded.sort(key=lambda r: (-anchor_score.get((r["chapter_no"], r["chunk_index"]), 0.0),
                                 r["chapter_no"], r["chunk_index"]))

    # 去重
    seen = set()
    unique = []
    for r in expanded:
        key = (r["chapter_no"], r["chunk_index"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def search(client, question, top_k=TOP_K):
    """把问题转成向量检索，再补回上下文"""
    results = client.search(
        COLLECTION_NAME,
        data=embed([question]),
        limit=top_k,
        output_fields=["chapter_no", "chapter", "chunk_index", "text"],
    )
    hits = [hit["entity"] | {"score": hit["distance"]} for hit in results[0]]

    # 只用命中最高的那个回目，避免多个回目混在一起干扰模型
    best_chapter = hits[0]["chapter_no"]
    anchor_hits = [h for h in hits if h["chapter_no"] == best_chapter]

    # 要原文/全文时整回补齐，否则只补前后 2 块
    full_keys = ("原文", "全文", "完整", "贴出", "贴出来", "原样", "全部")
    want_full = any(k in question for k in full_keys)
    window = 9999 if want_full else 2

    expanded = expand_hits(client, anchor_hits, window=window)

    anchor = {(h["chapter_no"], h["chunk_index"]): h["score"] for h in hits}
    merged = []
    for r in expanded:
        key = (r["chapter_no"], r["chunk_index"])
        merged.append({
            "chapter_no": r["chapter_no"],
            "chapter": r["chapter"],
            "chunk_index": r["chunk_index"],
            "text": r["text"],
            "score": anchor.get(key, 0.0),
            "is_hit": key in anchor,
        })
    return merged


def scalar_query(client, question):
    """计数类 / 目录类问题直接用标量字段查询，不走向量检索。
    能直接回答时返回字符串，否则返回 None。
    """
    # 1) 问一共多少回 / 几章 -> 数去重后的 chapter_no
    count_keys = ("多少回", "几回", "多少个章节", "多少章节", "多少章", "几个章节", "总共多少")
    if any(k in question for k in count_keys):
        rows = client.query(
            COLLECTION_NAME,
            filter="chapter_no > 0",
            output_fields=["chapter_no"],
            limit=16384,
        )
        chapters = sorted({r["chapter_no"] for r in rows})
        return f"《三国演义》共 {len(chapters)} 回。"

    # 2) 问有哪些回 / 回目列表
    list_keys = ("回目", "有哪些回", "所有回", "列出回", "章节列表")
    if any(k in question for k in list_keys):
        rows = client.query(
            COLLECTION_NAME,
            filter="chapter_no > 0",
            output_fields=["chapter_no", "chapter"],
            limit=16384,
        )
        seen = set()
        items = []
        for r in sorted(rows, key=lambda x: x["chapter_no"]):
            if r["chapter_no"] not in seen:
                seen.add(r["chapter_no"])
                items.append(f"第{r['chapter_no']}回 {r['chapter']}")
        return "\n".join(items)

    return None


def build_prompt(question, context):
    """按问题类型选 prompt：要原文就照抄，其它允许归纳总结"""
    full_keys = ("原文", "全文", "完整", "贴出", "贴出来", "原样", "全部")
    want_full = any(k in question for k in full_keys)

    if want_full:
        return (
            "你是《三国演义》专家。下面是原文片段。\n"
            "【重要】问题要求原文，你必须逐字照抄原文片段中的内容，"
            "不要概括、不要省略、不要改写、不要加自己的话，也不要加（略）之类。"
            "按原文顺序排列。\n\n"
            f"原文片段：\n{context}\n\n问题：{question}"
        )

    return (
        "你是《三国演义》专家。请根据下面的原文片段回答问题。\n"
        "可以用自己的话归纳、总结、推理；如果片段里信息不足，可以说片段中没有完整信息，"
        "但不要编造。原文常用字、号称呼人物（诸葛亮=孔明，刘备=玄德，关羽=云长/关公），请自行对应。\n"
        "回答最后另起一行写出处：，后面照抄你用到的【】里的完整回目，多个回用顿号隔开。\n\n"
        f"原文片段：\n{context}\n\n问题：{question}"
    )


def answer(question, hits):
    """把检索到的原文和问题一起交给大模型，让它根据原文回答"""
    context = "\n\n".join(f"【{h['chapter']}】\n{h['text']}" for h in hits)
    prompt = build_prompt(question, context)

    llm = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def format_text(text):
    """把连续长文按句号/问号/感叹号断行，方便阅读（不改动任何原文内容）"""
    # 在中文句号、问号、感叹号后面插入换行（如果后面还没有换行）
    return re.sub(r'([。！？])(?![”」』]?[\n])', r'\1\n', text)


def ask(client, question):
    # 先走标量查询：计数类 / 目录类问题直接用 INVERTED 索引算，不消耗 embedding
    scalar = scalar_query(client, question)
    if scalar is not None:
        print("\n回答：")
        print(scalar)
        return

    hits = search(client, question)
    print("\n检索到的原文：")
    for h in hits:
        print(f"  相似度 {h['score']:.3f} | {h['chapter']} | {h['text'][:40]}...")
    print("\n回答：")
    print(format_text(answer(question, hits)))


def main():
    client = MilvusClient(uri=MILVUS_URI)

    # 向量库还没建（或者运行时带 --rebuild 参数），才去切片入库
    if "--rebuild" in sys.argv or not client.has_collection(COLLECTION_NAME):
        build_database(client)
    client.load_collection(COLLECTION_NAME)

    # 一次性提问：python my_sanguo.py 诸葛亮是怎么死的
    questions = [a for a in sys.argv[1:] if a != "--rebuild"]
    if questions:
        ask(client, " ".join(questions))
        return

    # 交互式提问：直接运行，然后输入问题
    print("\n三国演义问答（输入 q 退出）")
    while True:
        question = input("\n请输入问题：").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if question:
            ask(client, question)


if __name__ == "__main__":
    main()
