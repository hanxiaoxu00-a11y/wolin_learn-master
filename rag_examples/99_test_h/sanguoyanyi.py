
from pymilvus import MilvusClient,DataType,FieldSchema,CollectionSchema
from rag_examples.milvus_config import MILVUS_URI, DEFAULT_DIMENSION, DEFAULT_METRIC_TYPE

# -----------------配置------------------
COLLECTION_NAME = "sanguo_chunks"
FILE_PATH = r"C:\\Users\\Windows\\Desktop\\hxx\\99999_others\\《三国演义》.txt"
CHUNK_SIZE = 500      # 每个块最大字数
CHUNK_OVERLAP = 80    # 相邻块重叠字数
MIN_CHUNK_LEN = 20    # 过滤掉太短的碎片
INSERT_BATCH = 128    # 每批插入条数

# 建表
def create_sanguo_collection(drop_existing=True):

    client = MilvusClient(uri=MILVUS_URI)
    # client = MilvusClient(uri = "http://127.0.0.1:19530:)

    print(f"创建集合：{COLLECTION_NAME}")

    if client.has_collection(COLLECTION_NAME):
        print(f"删除已存在的集合：{COLLECTION_NAME}")
        client.drop_collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="id",dtype=DataType.INT64,is_primary=True),
        FieldSchema(name="embedding",dtype=DataType.FLOAT_VECTOR,dim=DEFAULT_DIMENSION),
        # 切分后得文本块
        FieldSchema(name="content",dtype=DataType.VARCHAR,max_length=65535),
        # 第几回
        FieldSchema(name="chapter_no", dtype=DataType.INT64),
        # 章节名
        FieldSchema(name="chapter_title", dtype=DataType.VARCHAR, max_length=256),
        # 回内段落号
        FieldSchema(name="para_idx",dtype= DataType.INT64),
    ]
    # 关闭动态字段
    schema = CollectionSchema(fields=fields,auto_id=True,enable_dynamic_field=False)

    print("HNSW 索引正在创建")
    index_params = client.prepare_index_params()
    # 给向量列增加索引
    index_params.add_index(
        field_name="embedding",
        index_type="HNSW",
        metric_type=DEFAULT_METRIC_TYPE,
        params={"M":16,"efConstruction":200}
    )

    # 给章节名增加索引
    index_params.add_index(
        field_name="chapter_title",
        index_type="INVERTED"
    )

    # 给章节回数增加索引
    index_params.add_index(
        field_name="chapter_no",
        index_type="INVERTED"
    )

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )
    print("index success")
    client.load_collection(COLLECTION_NAME)
    print(f"✓ 集合 {COLLECTION_NAME} 创建成功，索引已建，已加载进内存")
    return client


# 大写转换
import re
CN_NUM = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '百': 100
}
def cn_to_int(s: str) -> int:
    """把 '二十七' / '一百零八' / '27' 统一转成 int"""
    s = s.strip()
    if s.isdigit():
        return int(s)
    total,num = 0,0
    for ch in s:
        v = CN_NUM.get(ch,0)
        if v == 10:
            num = (num if num else 1) * 10
        elif v == 100:
            num = (num if num else 1) * 100
        else:
            num += v
            total += num
            num = 0
    return total if total else num

# 滑窗切分函数
def slide_chunk(text,size=CHUNK_SIZE,overlap=CHUNK_OVERLAP):
    """滑窗切分：每块 size 字，相邻块重叠 overlap 字"""
    text= text.strip()
    if not text:
        return []
    if len(text)<=size:
        return [text]

    chunks = []
    start = 0
    step = size - overlap
    while start < len(text):
        chunk = text[start:start+size].strip()
        if len(chunk)>=MIN_CHUNK_LEN:
            chunks.append(chunk)
        if start + size >= len(text):
            break
        start += step
    return chunks


# 开切  解析 + 切分
def parse_and_chunk(file_path=FILE_PATH):
    with open(file_path,"r",encoding="utf-8") as f:
        text = f.read()
    chapter_re = re.compile(
        r'^\s*第([一二三四五六七八九十百零〇\d]+)回\s*(.+?)\s*$', re.M
    )
    matches = list(chapter_re.finditer(text))
    if not matches:
        raise ValueError("没匹配到任何回目，检查文件编码或格式")

    chapters = []
    # i 是索引  m是内容
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i+1].start() if i+1<len(matches) else len(text)
        '''
        r'^\s*(第[一二三四五六七八九十百零〇]+回)\s*(.+?)\s*$'
                  ^ ^ ^ ^ ^ ^ ^ ^ ^ ^ ^     ^ ^ ^ ^ ^ 
                    第1组：回目编号            第2组：标题
        '''
        chapters.append({
            "no":cn_to_int(m.group(1)),
            "title":m.group(2),
            "body":text[start:end].strip()   # 正文
        })
    print(f"✓ 解析出 {len(chapters)} 回")

    # 回内：先按段落聚合，攒够窗口再滑窗切
    records = []
    for ch in chapters:
        paras = [p.strip() for p in ch["body"].split("\n") if p.strip()]
        buf = ""
        para_idx = 0
        for p in paras:
            buf += p +"\n"
            if len(buf) >= CHUNK_SIZE:
                for c in slide_chunk(buf):
                    records.append({
                        "content": c,
                        "chapter_title": ch["title"],
                        "chapter_no":ch["no"],
                        "para_idx":para_idx,
                    })
                    para_idx += 1
                buf = ""
        for c in slide_chunk(buf):
            records.append({
                "content": c,
                "chapter_no": ch["no"],
                "chapter_title": ch["title"],
                "para_idx": para_idx,
            })
            para_idx += 1

    print(f"✓ 切分出 {len(records)} 个文本块")
    return records

# 插数
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBEDDING_MODEL = "text-embedding-v4"
EMBED_BATCH = 10          # text-embedding-v4 单次最多 10 条


def get_embed_client():
    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

def embed_texts(texts):
    """批量向量化，返回 list[list[float]]"""
    client = get_embed_client()
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            dimensions=DEFAULT_DIMENSION,   # 必须和建表 dim 一致
        )
        vectors.extend(item.embedding for item in resp.data)
        print(f"  向量化进度：{min(i + EMBED_BATCH, len(texts))}/{len(texts)}")
    return vectors


def write_sanguo_collection():
    """切片 + 向量化 + 写入 Milvus"""
    client = MilvusClient(uri=MILVUS_URI)

    # 1. 解析 + 切片
    records = parse_and_chunk()
    if not records:
        print("没有切出任何文本块，终止")
        return

    # 2. 向量化
    print("开始向量化...")
    vectors = embed_texts([r["content"] for r in records])
    for r, v in zip(records, vectors):
        r["embedding"] = v

    # 3. 建表（如果不存在）
    if not client.has_collection(COLLECTION_NAME):
        create_sanguo_collection()

    # 4. 分批插入（auto_id=True，不用传 id）
    total = len(records)
    for i in range(0, total, INSERT_BATCH):
        client.insert(COLLECTION_NAME, records[i:i + INSERT_BATCH])
        print(f"  插入进度：{min(i + INSERT_BATCH, total)}/{total}")

    # client.flush(COLLECTION_NAME)
    client.load_collection(COLLECTION_NAME)
    print(f"✓ 写入完成，共 {total} 条，集合：{COLLECTION_NAME}")

def search_sanguo(question, top_k=5, chapter_filter=None):
    """向量检索，返回命中的切片列表"""
    client = MilvusClient(uri=MILVUS_URI)

    q_vec = embed_texts([question])

    res = client.search(
        collection_name=COLLECTION_NAME,
        data=q_vec,
        limit=top_k,
        output_fields=["content", "chapter_no", "chapter_title", "para_idx"],
        filter=chapter_filter,
        search_params={
            "metric_type": DEFAULT_METRIC_TYPE,
            "params": {"ef": 64},
        },
    )

    hits = []
    for rank, hit in enumerate(res[0], 1):
        e = hit["entity"]
        print(f"[{rank}] 第{e['chapter_no']}回 {e['chapter_title']} "
              f"(块#{e['para_idx']}) 相似度={hit['distance']:.4f}")
        print(f"    {e['content'][:80]}...\n")
        hits.append(e | {"score": hit["distance"]})
    return hits

# ----------------------------- 第 6 步：生成回答（RAG 的 G） ------------------
def answer(question, hits):
    """把检索到的原文和问题一起交给大模型，让它根据原文回答"""
    # 1. 拼上下文：每段前面标上出处
    context = "\n\n".join(
        f"【第{h['chapter_no']}回 {h['chapter_title']}】\n{h['content']}"
        for h in hits
    )

    # 2. 提示词：约束它只用原文回答，并标注出处
    prompt = (
        "你是《三国演义》专家。请根据下面的原文片段，用通俗简洁的白话回答问题。\n"
        "注意：原文常用字、号称呼人物（如诸葛亮=孔明、刘备=玄德、关羽=云长/关公），"
        "请自行对应。片段里只有部分信息时，就根据已有信息尽量回答；"
        "只有片段和问题完全无关时，才回答“原文中没有找到相关内容”。\n"
        "每个片段开头的【】里是它出自的回目。回答时，每个要点后面用括号注明出自第几回，"
        "例如（第一零四回）；回答最后另起一行写“出处：”，后面照抄【】里的完整回目，"
        "只列真正用到的回，多回用顿号隔开。\n\n"
        f"原文片段：\n{context}\n\n问题：{question}"
    )

    # 3. 调大模型（复用你已有的 get_embed_client，同一个 key 和 base_url）
    llm = get_embed_client()
    resp = llm.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def ask(question, top_k=5):
    """检索 + 生成，一步到位"""
    hits = search_sanguo(question, top_k=top_k)
    if not hits:
        print("没检索到相关内容")
        return
    print("\n回答：")
    print(answer(question, hits))

# ============================ 主程序入口 ============================
if __name__ == "__main__":
    import sys

    client = MilvusClient(uri=MILVUS_URI)

    # ---------- 【首次运行专用】建表 + 建索引 + 切片 + 向量化 + 入库 ----------
    # 第二次及以后：把下面整个 if 块注释掉（或删掉），因为库和索引已经建好了
    # if not client.has_collection(COLLECTION_NAME):
    #     create_sanguo_collection()      # 建表 + 建 HNSW/INVERTED 索引 + load 进内存
    #     write_sanguo_collection()       # 读txt → 解析回目 → 滑窗切片 → 调embedding → 批量insert

    # ---------- 【日常使用】提问 ----------
    # 方式1：命令行直接带问题（只跑检索，不建表）
    #   python sanguoyanyi.py 关羽是怎么过五关斩六将的
    args = [a for a in sys.argv[1:] if a != "--rebuild"]
    if args:
        ask(" ".join(args))             # ask = search_sanguo 检索 + answer 大模型生成
    else:
        # 方式2：不带参数 → 进入交互问答，输入 q 退出
        print("\n三国演义问答（输入 q 退出）")
        while True:
            q = input("\n请输入问题：").strip()
            if q.lower() in ("q", "quit", "exit"):
                break
            if q:
                ask(q)


