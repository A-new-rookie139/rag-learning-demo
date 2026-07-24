#========== 1.导入依赖 ==========
import os
import torch
from transformers import AutoTokenizer, AutoModel
import faiss
import numpy as np
from openai import OpenAI

# ========== 2.加载BGE嵌入模型 ==========
# 模型路径
embed_path = r"model/bge-small-zh-v1.5"
tokenizer = AutoTokenizer.from_pretrained(embed_path)
embed_model = AutoModel.from_pretrained(embed_path)
embed_model.eval()  # 推理模式

# ========== 3.准备知识库文本 + 文本切片函数 ==========
docs = [
    "隆江猪脚饭的发源地在惠来隆江，位于广东省揭阳市。",
    "普宁肠粉和普宁豆腐是潮汕地区的特色美食，源于普宁市",
    "汕头市是我国的四大经济特区之一，揭阳市在潮汕地区是离他最近的市之一",
    "深圳是中国的科技与制造中心，靠近香港。",
    "广州位于珠江三角洲，以对外贸易著称。"
]

def split_text(text, chunk_size=50, overlap=20):
    """切割长文本，返回小块chunk列表"""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = start + chunk_size - overlap
    return chunks

# ========== 4.文本向量化函数 ==========
def get_embedding(text):
    """单条文本转向量，返回numpy数组"""
    with torch.no_grad():
        inputs = tokenizer(
            text,
            padding=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        model_output = embed_model(**inputs)
        # 取出CLS向量
        cls_vector = model_output.last_hidden_state[:, 0]
        # L2归一化
        cls_vector = torch.nn.functional.normalize(cls_vector, dim=-1, p=2)
    return cls_vector.numpy()

# ========== FAISS持久化工具函数 ==========
def save_faiss_index(index, save_path="rag_index.index"):
    """保存FAISS索引到本地文件"""
    faiss.write_index(index, save_path)
    print(f"索引已保存至：{save_path}")

def load_faiss_index(load_path="rag_index.index"):
    """从本地读取FAISS索引"""
    index = faiss.read_index(load_path)
    print(f"索引加载成功，向量数量：{index.ntotal}")
    return index

def save_documents(doc_list, save_path="doc_list.npy"):
    np.save(save_path, doc_list)

def load_documents(load_path="doc_list.npy"):
    doc_list = np.load(load_path, allow_pickle=True).tolist()
    return doc_list

# ========== 5.构建/加载FAISS向量库 ==========
index_file = "rag_index.index"
doc_file = "doc_list.npy"

if os.path.exists(index_file) and os.path.exists(doc_file):
    # 加载已有缓存
    index = load_faiss_index(index_file)
    docs = load_documents(doc_file)
else:
    # 首次构建索引
    emb_list = []
    for single_text in docs:
        vec = get_embedding(single_text)
        emb_list.append(vec)
    embs = np.vstack(emb_list)
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    print(f"向量库构建完成，共 {index.ntotal} 条向量")
    save_faiss_index(index, index_file)
    save_documents(docs, doc_file)

# ========== 6.检索函数 ==========
def search_knowledge(query, top_k=2):
    """输入问题，返回检索到的知识库文本列表"""
    query_vec = get_embedding(query)
    distances, indexes = index.search(query_vec, top_k)
    results_text = []
    for idx in indexes[0]:
        results_text.append(docs[idx])
    return results_text

# ========== 7.组装Prompt函数 ==========
def build_prompt(query, context_list):
    """拼接参考资料 + 用户问题，构造LLM提示词"""
    context = "\n".join(context_list)
    prompt = f"""请严格依据下面的参考资料回答用户问题，不要编造内容。
【参考资料】
{context}
【用户问题】
{query}"""
    return prompt

# ========== 8.通义千问 LLM 调用 ==========
# ⚠重要：不要把真实API_KEY直接写死上传到Github！
llm_client = OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="填入你自己的dashscope key"
)

def get_llm_answer(prompt):
    response = llm_client.chat.completions.create(
        model="qwen-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    return response.choices[0].message.content

# ====================== 【主程序测试入口】 ======================
if __name__ == "__main__":
    # 多条测试问题
    query_test = [
        "隆江猪脚饭出自哪里？",
        "普宁有什么特色美食？"
    ]

    for one_query in query_test:
        print(f"====用户问题：{one_query}====")
        retrieve_result = search_knowledge(one_query, top_k=1)
        # 打印检索到的参考资料
        for seg in retrieve_result:
            print(f"检索资料：{seg}")

        # 构造prompt并请求大模型
        prompt = build_prompt(one_query, retrieve_result)
        answer = get_llm_answer(prompt)
        print(f"AI回答：{answer}")
        print("-" * 60 + "\n")