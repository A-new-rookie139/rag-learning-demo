# Minimal RAG flow: embeddings (sentence-transformers) + FAISS + generation via transformers
# Usage:
# 1) pip install -r requirements.txt
# 2) python rag_min_example.py
#
# Note: replace the generation model with a suitable model or call an API (OpenAI) for better outputs.

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Example documents
docs = [
    "北京是中国的首都，位于华北平原。",
    "上海是中国的经济中心，陆家嘴有很多高楼。",
    "广州位于珠江三角洲，以对外贸易著称。",
    "深圳是中国的科技与制造中心，靠近香港。",
    "杭州因西湖和互联网公司而著名。"
]

# 1) Embeddings
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
embs = embed_model.encode(docs, convert_to_numpy=True)

# 2) FAISS index
d = embs.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embs)

# 3) Query
query = "哪个城市是中国的首都？"
q_emb = embed_model.encode([query], convert_to_numpy=True)

k = 2
D, I = index.search(q_emb, k)
retrieved = [docs[i] for i in I[0]]
print("Retrieved:", retrieved)

# 4) Build prompt
retrieved_text = "\n".join(retrieved)
prompt = f"根据以下资料回答问题：\n{retrieved_text}\n\n问题：{query}\n回答："

# 5) Generation (small model for demo; replace with suitable Chinese model or OpenAI API in practice)
model_name = "gpt2"  # 教学示例，gpt2 并不适合中文或条件生成，生产替换为更合适的模型或 API
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

input_ids = tokenizer(prompt, return_tensors="pt").input_ids
out = model.generate(input_ids, max_length=input_ids.shape[1]+50, do_sample=False)
ans = tokenizer.decode(out[0], skip_special_tokens=True)
print("Answer:\n", ans)