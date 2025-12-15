import os

# mirror
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

hf_cache_dir = "../../.cache"
os.environ["HF_HOME"] = hf_cache_dir
os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_cache_dir, "transformers")
os.environ["HF_DATASETS_CACHE"] = os.path.join(hf_cache_dir, "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_cache_dir, "hub")

import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torch.optim import AdamW
from tqdm.auto import tqdm
import torch.nn as nn
import time
import torch.nn.functional as F  # 加 F for cosine_similarity