# RAG-Agent-Week1-Starter

这个仓库是为第1周学习准备的 starter，包括：
- 环境依赖：requirements.txt
- PyTorch 入门示例：simple_mlp.py
- 最小 RAG 示例：rag_min_example.py
- 仓库初始化脚本：init_repo.sh

快速开始（使用 venv）：
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python simple_mlp.py
python rag_min_example.py
```

可选：使用 conda：
```bash
conda create -n rag-agent python=3.10 -y
conda activate rag-agent
pip install -r requirements.txt
```

我建议你把每一天的产物（训练日志、截图、遇到的问题）写成一个小的 md 文件并 push 到 GitHub，作为作品集的一部分。