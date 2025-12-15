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

import time


local_time = time.localtime(time.time())
formatted_time = time.strftime('%Y%m%d%H%M%S', local_time)

# device 
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# GQADataset - todo: check
class GQADataset(Dataset):
    def __init__(self, data_file, image_dir, graphs, neg_graphs, vis_processors, txt_processors, model):
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        self.keys = list(self.data.keys())[:2000]
        self.image_dir = image_dir
        self.model = model
        self.vis_processors = vis_processors
        self.txt_processors = txt_processors
        self.graphs = graphs or {}
        self.neg_graphs = neg_graphs or {}

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        item = self.data[self.keys[idx]]
        # 兼容不同 image id 字段名
        image_id = None
        for k in ('imageId', 'image_id', 'img_id', 'image'):
            if isinstance(item, dict) and k in item:
                image_id = str(item[k])
                break
        if image_id is None:
            # fallback to key itself
            image_id = str(self.keys[idx])

        image_path = f"{self.image_dir}/{image_id}.jpg"

        # 图像预处理（可能抛错需确保图片存在）
        image = Image.open(image_path).convert('RGB')
        processed_image = self.vis_processors['eval'](image)

        # graph_data: 从 graphs 中取值（图保存在 CPU），如果不存在则为 None（训练时用零向量占位）
        graph_data = self.graphs.get(str(image_id), None)
        neg_graph_data = self.neg_graphs.get(str(image_id), None)  # 加负graph

        # 文本处理
        question = self.txt_processors['eval'](item['question'])
        answer = self.txt_processors['eval'](item['answer'])

        return {
        "image": processed_image, 
        "question": question, 
        "answer": answer, 
        "graph_data": graph_data, 
        "neg_graph_data": neg_graph_data
        }

def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    questions = [item['question'] for item in batch]
    answers = [item['answer'] for item in batch]
    graphs = [item['graph_data'] for item in batch]
    neg_graphs = [item['neg_graph_data'] for item in batch]

    return {
        "image": images, 
        "question": questions, 
        "answer": answers, 
        "graph_data": graphs, 
        "neg_graph_data": neg_graphs
        }

# model
model, vis_processors, txt_processors = load_model_and_preprocess(
    "blip2_t5",
    "pretrain_flant5xl",
    is_eval=False,
    device=device,
)

# load data
with open(cfg["data"]["graph_path"], "rb") as f:
    sample_graphs = torch.load(f)

with open(cfg["data"]["neg_graph_path"], "rb") as f:
    neg_sample_graphs = torch.load(f)

if cfg["train"]["use_graph_encoder"]:
    if cfg["train"]["graph_encoder_type"].lower() == "gat":
        from graph_encoder.GATEncoder import GATEncoder
        graph_encoder = GATEncoder(
            num_relations=num_relations
        ).to(device)
    elif cfg["train"]["graph_encoder_type"].lower() == "gatv2":
        from graph_encoder.GATv2Encoder import GATv2Encoder
        graph_encoder = GATv2Encoder().to(device)
    else: # gcn or others
        from graph_encoder.GCNEncoder import GCNEncoder   
        if cfg["train"]["graph_encoder_type"].lower() != "gcn":
            print("Use default encoder GCN.")
        graph_encoder = GCNEncoder().to(device)
