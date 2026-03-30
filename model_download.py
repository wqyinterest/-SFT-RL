import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', cache_dir=r'S:\LLM\Model', revision='master')

# 'Qwen/Qwen2-7B-Chat'          # Qwen2 7B对话版
# 'Qwen/Qwen2.5-14B-Instruct'   # Qwen2.5 14B指令版
# 'Qwen/Qwen3-8B-Instruct'      # Qwen3 8B指令版