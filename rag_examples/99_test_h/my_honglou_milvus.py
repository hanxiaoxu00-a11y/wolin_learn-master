# =============================================================================
# 红楼梦 — 切片 + 存入 Milvus（数据库 my_database，集合 my_honglou）
# =============================================================================
# 建表逻辑（只用 has_collection 判断，不用 stats / count）：
#   没有表        → 建表 + 切分 + 向量化 + 插数
#   有表但没数据  → 有切片缓存就只插数，没有才切分 + 向量化 + 插数
#   有表且有数据  → 什么都不做，只查询
# 切片方式：按“回”切章节，章内滑动窗口切片（默认 500 字，重叠 50 字）
# 不调用 flush。
#
# 运行（在 99_test_h 目录下）：
#   python my_honglou_milvus.py
# =============================================================================

import os
import re
import sys
import json
import hashlib
import logging

# 静音 pymilvus 内部日志
logging.getLogger("pymilvus").setLevel(logging.CRITICAL)

from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient, DataType

RAG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.append(RAG_DIR)
from milvus_config import MILVUS_URI

load_dotenv(os.path.join(RAG_DIR, ".env"))
load_dotenv()

# ----------------------------- 配置 -----------------------------------------
BOOK_PATH = r"C:\Users\Windows\Desktop\hxx\99999_others\红楼梦.txt"
DB_NAME = "my_database"                  # 已存在的数据库
COLLECTION_NAME = "my_honglou"           # 新建的表名
CHUNK_SIZE = 500                         # 每个切片最多多少字
OVERLAP = 50                             # 相邻切片重叠多少字
EMBEDDING_MODEL = "text-embedding-v4"
DIMENSION = 1024
BATCH_SIZE = 10                          # text-embedding-v4 每次最多 10 条
TOP_K = 5                                # 每次检索取最相似的几个切片
LLM_MODEL = "qwen-plus"                  # 用来生成对话的大模型

# 切片向量缓存：有这张表但还没插数时，直接读缓存插数，不再调 embedding
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          f"vector_cache_{COLLECTION_NAME}.json")

CLIENT = None


def get_client():
    """连接 my_database，全局复用一个 MilvusClient"""
    global CLIENT
    if CLIENT is None:
        CLIENT = MilvusClient(uri=MILVUS_URI, db_name=DB_NAME)
    return CLIENT


# ----------------------------- 第 1 步：读取并按“回”切章节 -------------------
def load_chapters(path):
    """返回 [(章节标题, 章节正文), ...]"""
    with open(path, encoding="utf-8") as f:
        text = f.read()

    # 文件末尾的“资源说明”不是正文，去掉
    text = text.split("──────")[0]

    # 用【第X回 ……】作为分隔
    parts = re.split(r"【(第[一二三四五六七八九十百零〇]+回[^】]*)】", text)
    chapters = []
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = re.sub(r"\s+", "", parts[i + 1])
        if len(body) < 50:
            continue
        chapters.append((title, body))
    return chapters


# ----------------------------- 第 2 步：滑动切片 -----------------------------
def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """每 chunk_size 字切一段，下一段往回退 overlap 字（滑动窗口）"""
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def make_chunks(chapters):
    records = []
    for chapter_no, (title, body) in enumerate(chapters, start=1):
        for idx, piece in enumerate(split_text(body)):
            records.append({
                "chapter_no": chapter_no,
                "chapter": title,
                "chunk_index": idx,
                "text": piece,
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
        if len(texts) > 1:
            print(f"  向量化进度：{min(i + BATCH_SIZE, len(texts))}/{len(texts)}")
    return vectors


def cache_key(records):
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


# ----------------------------- 第 4 步：建表 / 插数 --------------------------
def create_collection(client):
    schema = client.create_schema(auto_id=True, description="红楼梦滑动切片")
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("chapter_no", DataType.INT64)
    schema.add_field("chapter", DataType.VARCHAR, max_length=512)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)  # 按字节算，中文 1 字 3 字节
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSION)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

    client.create_collection(COLLECTION_NAME, schema=schema, index_params=index_params)
    print(f"已创建表 {DB_NAME}.{COLLECTION_NAME}")


def insert_records(client, records, vectors):
    for i in range(0, len(records), 200):
        batch = records[i:i + 200]
        rows = [{**r, "vector": v} for r, v in zip(batch, vectors[i:i + 200])]
        client.insert(COLLECTION_NAME, rows)
    print(f"已插入 {len(records)} 条")


def ensure_data():
    """按需求三段式判断：没有表 → 建表；有表没数据 → 插数；有表有数据 → 不动"""
    client = get_client()

    if not client.has_collection(COLLECTION_NAME):
        print(f"没有表 {COLLECTION_NAME}：建表 + 切分 + 插数")
        chapters = load_chapters(BOOK_PATH)
        print(f"共切出 {len(chapters)} 回")
        records = make_chunks(chapters)
        print(f"共切出 {len(records)} 个切片")
        vectors = load_vector_cache(records)
        create_collection(client)
        insert_records(client, records, vectors)
        return

    if not client.query(COLLECTION_NAME, filter="id >= 0", output_fields=["id"], limit=1):
        print(f"表 {COLLECTION_NAME} 存在但没有数据：插数")
        chapters = load_chapters(BOOK_PATH)
        records = make_chunks(chapters)
        print(f"共切出 {len(records)} 个切片")
        vectors = load_vector_cache(records)   # 有缓存就跳过 embedding
        insert_records(client, records, vectors)
        return

    print(f"表 {COLLECTION_NAME} 已有数据：只查询")


def load_collection():
    get_client().load_collection(COLLECTION_NAME)


# ----------------------------- 第 5 步：检索 --------------------------------
def search(client, question, top_k=TOP_K):
    """把问题转成向量，去 Milvus 找最相似的 top_k 个切片"""
    results = client.search(
        COLLECTION_NAME,
        data=embed([question]),
        limit=top_k,
        output_fields=["chapter_no", "chapter", "chunk_index", "text"],
    )
    return [hit["entity"] | {"score": hit["distance"]} for hit in results[0]]


def get_context(client, chapter_no):
    """把命中的回目整回取回，交给大模型当背景（不显示给用户）"""
    rows = client.query(
        COLLECTION_NAME,
        filter=f"chapter_no == {chapter_no}",
        output_fields=["chapter_no", "chapter", "chunk_index", "text"],
    )
    rows.sort(key=lambda r: r["chunk_index"])
    # 滑动切片之间有重叠，拼接时去掉重叠部分
    pieces = []
    for r in rows:
        if pieces and r["text"][:OVERLAP] == pieces[-1][-OVERLAP:]:
            pieces.append(r["text"][OVERLAP:])
        else:
            pieces.append(r["text"])
    return rows[0]["chapter"], "".join(pieces)


# ----------------------------- 第 6 步：生成对话 ------------------------------
def ask(question, role="", history=None):
    client = get_client()
    hits = search(client, question)

    chapters = []
    for h in hits:
        if h["chapter_no"] not in [c[0] for c in chapters]:
            chapters.append((h["chapter_no"], *get_context(client, h["chapter_no"])))
    context = "\n\n".join(f"【{title}】\n{body}" for _, title, body in chapters)

    if role:
        who = f"你现在扮演《红楼梦》里的{role}，用{role}的口吻说话。"
    else:
        who = ("你自己选《红楼梦》里最合适的一个或几个角色（如林黛玉、薛宝钗、贾宝玉等），"
               "用他们的口吻说话。")

    prompt = (
        "下面是《红楼梦》原文片段，只作为背景，不要输出这些原文。\n"
        f"{who}\n"
        "要求：\n"
        "1. 不要复述、不要显示任何原文内容，也不要说明出自第几回。\n"
        "2. 只输出一个 JSON 对象，不要 markdown 代码块，格式严格如下：\n"
        '{"messages": [{"speaker": "说话人", "text": "说的话"}]}\n'
        "3. messages 可以有多条，像在对话。每一条 text 就是一条说的话，不要写成一大段独白。\n"
        "4. 需要动作、神态时，用中文括号写在 text 最前面，"
        "例如：{\"speaker\": \"林黛玉\", \"text\": \"（掩口笑道）宝哥哥又来胡说了。\"}，"
        "前端会把括号里的动作单独显示成旁白。\n\n"
        f"原文片段：\n{context}\n\n问题：{question}"
    )

    messages = []
    for item in (history or []):
        label = f"（{item.get('narration')}）" if item.get("narration") else ""
        messages.append({
            "role": "assistant" if item.get("role") == "assistant" else "user",
            "content": label + item.get("text", ""),
        })
    messages.append({"role": "user", "content": prompt})

    llm = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    return data.get("messages", [])


if __name__ == "__main__":
    ensure_data()
    load_collection()
    print("准备完成")
