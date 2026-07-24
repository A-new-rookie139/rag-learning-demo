import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
import torch
import os

# ---------------------- 阶段0：准备知识库文档 ----------------------
docs = [
    "北京是中国的首都，位于华北平原。",
    "上海是中国的经济中心，陆家嘴有很多高楼。",
    "广州位于珠江三角洲，以对外贸易著称。",
    "深圳是中国的科技与制造中心，靠近香港。",
    "杭州因西湖和互联网公司而著名。"
]

# ---------------------- 阶段1：原生transformers加载BGE模型 ----------------------
embed_path = r"model/bge-small-zh-v1.5"
embed_tokenizer = AutoTokenizer.from_pretrained(embed_path)
embed_model = AutoModel.from_pretrained(embed_path)

def get_embedding(texts, instruction=""):
    input_texts = [instruction + t for t in texts]
    encoded = embed_tokenizer(input_texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        model_output = embed_model(**encoded)
    # BGE标准：取CLS向量并归一化
    embeddings = model_output[0][:, 0]
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.numpy()

# 文档向量
embs = get_embedding(docs)

# ---------------------- 阶段2：FAISS构建向量检索库 ----------------------
d = embs.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embs)

# ---------------------- 阶段3：用户问题 + 向量检索 ----------------------
query = "哪个城市靠近香港？"
query_instruction = "Represent this sentence for searching relevant passages: "
q_emb = get_embedding([query], instruction=query_instruction)

k = 1
D, I = index.search(q_emb, k)
retrieved = [docs[i] for i in I[0]]
print("Retrieved:", retrieved)

# ---------------------- 阶段4：构造Prompt ----------------------
retrieved_text = "\n".join(retrieved)
prompt = f"""严格遵守规则：
1. 仅根据【参考资料】作答，不能使用外部知识；
2. 只输出城市名称，不要多余描述，禁止长篇大论。

【参考资料】
{retrieved_text}
【问题】{query}
【回答】"""

# ---------------------- 阶段5：Qwen2中文大模型生成答案 ----------------------
model_name = r"model/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

inputs = tokenizer(prompt, return_tensors="pt")
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]

out = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=10,    # 缩短最大生成长度，强制短句
    do_sample=False,
    eos_token_id=tokenizer.eos_token_id
)
ans = tokenizer.decode(out[0], skip_special_tokens=True)
print("Answer:\n", ans)