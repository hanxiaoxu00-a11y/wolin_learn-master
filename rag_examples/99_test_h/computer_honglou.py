# =============================================================================
# 红楼梦 — 文档切片 + 存入 Milvus + RAG 问答
# =============================================================================
# 流程：
#   1. 读取《红楼梦》txt
#   2. 按“回”切成章节（共 120 回，原文里每回标题形如【第一回 ……】）
#   3. 每回再按固定长度切片（带重叠，避免一句话被切断后丢失上下文）
#   4. 调用阿里云 text-embedding-v4 把每个切片转成 1024 维向量
#   5. 写入 Milvus 集合 dream_of_red_mansions，可在 Attu 里直接查看
#   6. 提问：问题转向量 → 在 Milvus 里检索相似切片 → 交给 qwen-plus 根据原文回答，并注明第几回
#
# 运行（在 wolin_learn-master 目录下）：
#   交互提问：.venv\Scripts\python.exe "Dream of red building/Dream of red building.py"
#   单次提问：.venv\Scripts\python.exe "Dream of red building/Dream of red building.py" 林黛玉是怎么死的
#   重建向量库：.venv\Scripts\python.exe "Dream of red building/Dream of red building.py" --rebuild
#   （向量库不存在时会自动先建库，已存在就直接提问，不会重复调用 embedding）
# =============================================================================

import os
import re
import sys

from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient, DataType

# 复用 rag_examples 目录下的 milvus_config.py 和 .env（API Key、Milvus 地址都在那里）
RAG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rag_examples")
sys.path.append(RAG_DIR)
load_dotenv(os.path.join(RAG_DIR, ".env"))
from milvus_config import MILVUS_URI

# ----------------------------- 配置 -----------------------------------------
BOOK_PATH = r"D:\红楼梦.txt"
COLLECTION_NAME = "dream_of_red_mansions"   # Attu 里看到的集合名
CHUNK_SIZE = 500                     # 每个切片最多多少字
OVERLAP = 50                         # 相邻切片重叠多少字
EMBEDDING_MODEL = "text-embedding-v4"
DIMENSION = 1024
BATCH_SIZE = 10                      # text-embedding-v4 每次最多 10 条
TOP_K = 5                            # 每次检索取最相似的几个切片
LLM_MODEL = "qwen-plus"              # 用来根据原文生成回答的大模型


# ----------------------------- 第 1 步：读取并按“回”切章节 -------------------
def load_chapters(path):
    """返回 [(章节标题, 章节正文), ...]"""
    with open(path, encoding="utf-8") as f:
        text = f.read()

    # 文件末尾有一段用 ───── 包起来的“资源说明”，不是小说正文，去掉
    text = text.split("──────")[0]

    # 用【第X回 ……】作为分隔，例如：【第一回 甄士隐梦幻识通灵 贾雨村风尘怀闺秀】
    parts = re.split(r"【(第[一二三四五六七八九十百零〇]+回[^】]*)】", text)
    # re.split 带括号会保留分隔符：[开头, 标题1, 正文1, 标题2, 正文2, ...]
    chapters = []
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = re.sub(r"\s+", "", parts[i + 1])   # 去掉多余空白、换行
        if len(body) < 50:   # 防止有空章节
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


# ----------------------------- 第 4 步：建集合并写入 Milvus -------------------
def create_collection(client):
    if client.has_collection(COLLECTION_NAME):
        print(f"集合 {COLLECTION_NAME} 已存在，先删除重建")
        client.drop_collection(COLLECTION_NAME)

    schema = client.create_schema(auto_id=True, description="红楼梦切片")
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

    # 3. 向量化
    print("开始向量化...")
    vectors = embed([r["text"] for r in records])
    for r, v in zip(records, vectors):
        r["vector"] = v

    # 4. 写入 Milvus
    create_collection(client)
    for i in range(0, len(records), 200):
        client.insert(COLLECTION_NAME, records[i:i + 200])
    client.flush(COLLECTION_NAME)   # 落盘，Attu 里的条数才会马上显示
    client.load_collection(COLLECTION_NAME)
    print(f"写入完成，共 {len(records)} 条，可在 Attu 中查看集合 {COLLECTION_NAME}")


# ----------------------------- 第 5 步：检索（RAG 的 R） ----------------------
def search(client, question, top_k=TOP_K):
    """把问题转成向量，去 Milvus 找最相似的 top_k 个切片"""
    results = client.search(
        COLLECTION_NAME,
        data=embed([question]),
        limit=top_k,
        output_fields=["chapter", "text"],
    )
    return [hit["entity"] | {"score": hit["distance"]} for hit in results[0]]


# ----------------------------- 第 6 步：生成回答（RAG 的 G） ------------------
def answer(question, hits):
    """把检索到的原文和问题一起交给大模型，让它根据原文回答"""
    context = "\n\n".join(f"【{h['chapter']}】\n{h['text']}" for h in hits)
    prompt = (
        "你是《红楼梦》专家。请根据下面的原文片段，用通俗简洁的白话回答问题。\n"
        "注意：原文常用别称称呼人物（如贾宝玉=宝二爷/怡红公子、林黛玉=林妹妹/颦儿/潇湘妃子、"
        "薛宝钗=宝姑娘/宝丫头、王熙凤=凤姐/凤丫头/琏二奶奶、贾母=老太太/史太君），请自行对应。"
        "片段里只有部分信息时，就根据已有信息尽量回答；"
        "只有片段和问题完全无关时，才回答“原文中没有找到相关内容”。\n"
        "每个片段开头的【】里是它出自的回目。回答时，每个要点后面用括号注明出自第几回，"
        "例如（第九十八回）；回答最后另起一行写“出处：”，后面照抄【】里的完整回目，"
        "只列真正用到的回，多回用顿号隔开。\n\n"
        f"原文片段：\n{context}\n\n问题：{question}"
    )
    llm = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def ask(client, question):
    hits = search(client, question)
    print("\n检索到的原文：")
    for h in hits:
        print(f"  相似度 {h['score']:.3f} | {h['chapter']} | {h['text'][:40]}...")
    print("\n回答：")
    print(answer(question, hits))


def main():
    client = MilvusClient(uri=MILVUS_URI)

    # 向量库还没建（或者运行时带 --rebuild 参数），才去切片入库
    if "--rebuild" in sys.argv or not client.has_collection(COLLECTION_NAME):
        build_database(client)
    client.load_collection(COLLECTION_NAME)

    # 一次性提问：python "Dream of red building.py" 林黛玉是怎么死的
    questions = [a for a in sys.argv[1:] if a != "--rebuild"]
    if questions:
        ask(client, " ".join(questions))
        return

    # 交互式提问：直接运行，然后输入问题
    print("\n红楼梦问答（输入 q 退出）")
    while True:
        question = input("\n请输入问题：").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if question:
            ask(client, question)


if __name__ == "__main__":
    main()
