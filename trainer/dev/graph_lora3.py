"""
graph_lora2.py, blip2_lora 的 graph 注入版本2 —— 已更新以支持 RGCN、GPU 与 CPU 保存的 graph.pkl 加载。
增加负样本：用 neg_graphs.pkl 生成负 graph features，计算 L_graph_neg (BCE on sim_pos > sim_neg)。
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

hf_cache_dir = "/media/disk/Backup/04drive/13hias/project178/cache178"
os.environ["HF_HOME"] = hf_cache_dir
os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_cache_dir, "transformers")
os.environ["HF_DATASETS_CACHE"] = os.path.join(hf_cache_dir, "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_cache_dir, "hub")

import warnings
warnings.filterwarnings("ignore")

import json
import torch
from graph_encoder import GraphEncoder
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm
from lavis.common.registry import registry
from torch_geometric.data import Data
from peft import LoraConfig, get_peft_model
from lavis.models import load_model_and_preprocess
from torch.optim import AdamW
from tqdm.auto import tqdm
import torch.nn as nn
import time
import torch.nn.functional as F  # 加 F for cosine_similarity

cfg = {
    "train": {
        "use_l_graph": True,
        "use_l_graph_neg": False,
        "use_graph_encoder": True,
        "lambda_g": 0.05,
        "lambda_n": 0.05,
        "batch_size": 4,
        "accumulation_steps": 1,
        "graph_encoder_type": "gat",
        "lr": 5e-5,
        "n_epochs": 1,
        "l_neg_type": "bce",
        "l_graph_type": "mse",
        "fuse_vg_vqa": False
    },
    "margin": {
        "margin": 1
    },
    "GAT": {
        "edge_dim": 64
    },
    "data": {
        "train": {
            "graph_path": "sample_graphs.pkl",
            "neg_graph_path": "neg_graphs.pkl",
            "question_path": "gqa_sample_questions.json",
            "image_path": "data/VQA/images",
        }
    }
}

if cfg["train"]["fuse_vg_vqa"]:
    cfg["data"]["train"]["graph_path"] = "fused_sample_graphs.pkl"
    cfg["data"]["train"]["neg_graph_path"] = "fused_neg_graphs.pkl"

    print("use fused data(VG+GQA)")


print(
f"""\n
[Train Config]\n
\tbatch size:         {cfg['train']["batch_size"]}
\tepochs:             {cfg['train']["n_epochs"]}
\taccumulation steps: {cfg["train"]["accumulation_steps"]}
\tlambda_g:           {cfg['train']["lambda_g"]}
\tlambda_n:           {cfg["train"]["lambda_n"]}\n
\tGraphEncoder:       {cfg['train']["graph_encoder_type"].upper() if cfg['train']["use_graph_encoder"] else "off"}
\tL_graph:            {cfg["train"]["l_graph_type"] if cfg["train"]["use_l_graph"] else "off"}
\tL_neg:              {cfg["train"]["l_neg_type"] if cfg["train"]["use_l_graph_neg"] else "off"}\n
\t
""")
local_time = time.localtime(time.time())
formatted_time = time.strftime('%Y%m%d%H%M%S', local_time)

# 设备优选逻辑：尝试使用 cuda:1，如果不可用退回到 cuda:0 / cpu
if torch.cuda.is_available():
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
else:
    device = torch.device("cpu")
print("Using device:", device)

class GQADataset(Dataset):
    def __init__(self, data_file, image_dir, graphs, neg_graphs, vis_processors, txt_processors, model):
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        # 使用全部样本（之前只取前500），保持 imageId 字段兼容
        self.keys = list(self.data.keys())[:100]
        self.image_dir = image_dir
        self.model = model
        self.vis_processors = vis_processors
        self.txt_processors = txt_processors
        # graphs 在磁盘上以 CPU tensors 保存，这里保持为 dict (keys are strings)
        self.graphs = graphs or {}
        self.neg_graphs = neg_graphs or {}  # 加负graphs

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

        return {"image": processed_image, "question": question, "answer": answer, "graph_data": graph_data, "neg_graph_data": neg_graph_data}

def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    questions = [item['question'] for item in batch]  # list
    answers = [item['answer'] for item in batch]
    graphs = [item['graph_data'] for item in batch]
    neg_graphs = [item['neg_graph_data'] for item in batch]  # 加负graphs
    return {"image": images, "question": questions, "answer": answers, "graph_data": graphs, "neg_graph_data": neg_graphs}

# ----- model + processors -----
model, vis_processors, txt_processors = load_model_and_preprocess(
    "blip2_t5",
    "pretrain_flant5xl",
    is_eval=False,
    device=device,
)

# 加载 graphs（注意 map_location='cpu'，文件中 tensor 应为 CPU，避免 OOM）
with open(cfg["data"]["train"]["graph_path"], "rb") as f:
    sample_graphs = torch.load(f, map_location="cpu")

# 加载 neg_graphs
with open(cfg["data"]["train"]["neg_graph_path"], "rb") as f:
    neg_sample_graphs = torch.load(f, map_location="cpu")

# 尝试加载 edge_label_map.json 以获取 relation 类别数
num_relations = 128
if os.path.exists("edge_label_map_all.json"):
    try:
        with open("edge_label_map_all.json", "r") as fm:
            lab_map = json.load(fm)
            num_relations = len(lab_map)
            print("Loaded edge_label_map_all.json, num_relations =", num_relations)
    except Exception:
        print("Failed to load edge_label_map_all.json, using default num_relations =", num_relations)
else:
    print("edge_label_map_all.json not found, using default num_relations =", num_relations)

# Create dataset/dataloader
dataset = GQADataset(cfg["data"]["train"]["question_path"], cfg["data"]["train"]["image_path"], sample_graphs, neg_sample_graphs, vis_processors, txt_processors, model)
dataloader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=collate_fn)
accumulation_steps = cfg["train"]["accumulation_steps"]
# 冻结 visual encoder 与 t5（如需）
for param in model.visual_encoder.parameters(): param.requires_grad = False
for param in model.t5_model.parameters(): param.requires_grad = False

# LoRA 配置并应用到 Qformer
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["query", "key", "value", "dense"],
    lora_dropout=0.05,
    bias="none"
)
model.Qformer = get_peft_model(model.Qformer, lora_config)

def print_trainable_parameters(model, graph_encoder):
    trainable_params = 0
    all_params = 0
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    trainable_ratio = trainable_params / all_params if all_params > 0 else 0
    print(f"模型可训练参数: {trainable_params:,} ({trainable_ratio:.2%})")
    print(f"总参数: {all_params:,}")
    for name, param in graph_encoder.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    trainable_ratio = trainable_params / all_params if all_params > 0 else 0
    print(f"可训练参数（含图编码器）: {trainable_params:,} ({trainable_ratio:.2%})")
    print(f"总参数（含图编码器）: {all_params:,}")


# ----- 训练准备 -----
from torch.nn import CrossEntropyLoss
import torch.amp as amp
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(f'runs/graph_lora2_experiment_{formatted_time}')

# GraphEncoder 使用 RGCN，需要把 num_relations 传入
# 为避免在 GPU 上运行大批量 RGCN 导致 OOM，把 GraphEncoder 放到 CPU 上计算 graph features，
# 然后把计算结果移动到 GPU 与模型特征对齐。Optimizer 需包含 graph_encoder 的参数（CPU 上）。
if cfg["train"]["use_graph_encoder"]:
    if cfg["train"]["graph_encoder_type"].lower() == "gat":
        from graph_encoder import GATEncoder
        # 先在构造函数中传入 relation_map，再用 .to() 指定 device
        graph_encoder = GATEncoder(
            num_relations=num_relations,
        ).to(torch.device("cpu"))
    elif cfg["train"]["graph_encoder_type"].lower() == "gatv2":
        from graph_encoder import GATv2Encoder
        graph_encoder = GATv2Encoder().to(torch.device("cpu"))
    else: # gcn or others
        if cfg["train"]["graph_encoder_type"].lower() != "gcn":
            print("Use default encoder GCN.")
        graph_encoder = GraphEncoder().to(torch.device("cpu"))
print_trainable_parameters(model, graph_encoder)
scaler = amp.GradScaler(enabled=True)

# 把 optimizer 放在 graph_encoder 创建之后，包含 model + graph_encoder 的可训练参数
optimizer = AdamW(list(model.parameters()) + list(graph_encoder.parameters()), lr=cfg["train"]["lr"]*accumulation_steps)

n_epochs = cfg["train"]["n_epochs"]

for epoch in range(n_epochs):
    model.train()
    batch_bar = tqdm(dataloader, desc=f"Epoch {epoch}", unit="batch")
    for batch_idx, batch in enumerate(batch_bar):
        images = batch["image"].to(device)
        questions = batch["question"]
        answers = batch["answer"]
        if cfg["train"]["use_graph_encoder"]:
            graphs = batch["graph_data"]
            if cfg["train"]["use_l_graph_neg"]:
                neg_graphs = batch["neg_graph_data"]  # 加负graphs

        # 1) 在 GPU 上计算视觉与 Q-Former 特征（使用 autocast）
        with amp.autocast(device_type="cuda", enabled=(device.type.startswith("cuda")), dtype=torch.bfloat16):
            vision_feats = model.visual_encoder(images)
            image_atts = torch.ones(vision_feats.size()[:-1], dtype=torch.long).to(device)

            qformer_out = model.Qformer.bert(
                encoder_hidden_states=vision_feats,
                query_embeds=model.query_tokens,
                encoder_attention_mask=image_atts,
                return_dict=True
            )
            lora_feat_cls = qformer_out.last_hidden_state[:, 0, :]  # [B, hidden_dim]

       # 2) 在 CPU 上逐样本计算 graph features（GraphEncoder 在 CPU）
        graph_feats_list = []
        neg_graph_feats_list = []
        if cfg["train"]["use_graph_encoder"]:
            for g_data in graphs:
                if g_data is None:
                    # 占位：在 GPU 上创建零向量，避免后续移动
                    graph_feats_list.append(torch.zeros((1, lora_feat_cls.size(-1)), device=device))
                    continue
                # g_data 保存在 CPU（tensor），直接传入 graph_encoder（在 CPU）
                out_cpu = graph_encoder(g_data)  #  返回 CPU tensor [feat_dim]
                # 移动到 GPU，与 lora_feat_cls 对齐
                graph_feats_list.append(out_cpu.unsqueeze(0).to(device))
            graph_feat = torch.cat(graph_feats_list, dim=0)  # [B, feat_dim] on GPU
            if cfg["train"]["use_l_graph"]:
                if cfg["train"]["l_graph_type"].lower() == "mmd":
                    def mmd(x, y, sigma=1.0):
                        xx = torch.exp(-torch.cdist(x, x)**2 / (2*sigma))
                        yy = torch.exp(-torch.cdist(y, y)**2 / (2*sigma))
                        xy = torch.exp(-torch.cdist(x, y)**2 / (2*sigma))
                        return xx.mean() + yy.mean() - 2 * xy.mean()
                    l_graph = mmd(lora_feat_cls, graph_feat)
                else:
                    if cfg["train"]["l_graph_type"].lower() != "mse":
                        print("Use default MSE.")
                    l_graph = torch.mean((lora_feat_cls - graph_feat) ** 2)

            
            if cfg["train"]["use_l_graph_neg"]:
                for neg_g_data in neg_graphs:
                    if neg_g_data is None:
                        neg_graph_feats_list.append(torch.zeros((1, lora_feat_cls.size(-1)), device=device))
                        continue
                    # with torch.no_grad(): # safe check, good remove.
                    out_neg_cpu = graph_encoder(neg_g_data).to(dtype=torch.bfloat16).to(device)
                    neg_graph_feats_list.append(out_neg_cpu.unsqueeze(0).to(device))
                neg_graph_feat = torch.cat(neg_graph_feats_list, dim=0)  # [B, feat_dim] on GPU
                if cfg["train"]["l_neg_type"].lower() == "infonce":
                    anchor = F.normalize(lora_feat_cls, dim=-1)
                    pos = F.normalize(graph_feat, dim=-1)
                    neg = F.normalize(neg_graph_feat, dim=-1)

                    # 拼在一起：[B, 1+Nneg, D]
                    all_feats = torch.cat([pos.unsqueeze(1), neg.unsqueeze(1)], dim=1)
                    # 相似度 [B, 1+Nneg]
                    sim = torch.bmm(anchor.unsqueeze(1), all_feats.transpose(1,2)).squeeze(1) / 0.07  # τ=0.07 温度

                    labels = torch.zeros(sim.size(0), dtype=torch.long, device=sim.device)  # 正样本在第0个位置
                    l_graph_neg = F.cross_entropy(sim, labels)
                elif cfg["train"]["l_neg_type"].lower() == "margin":
                    margin = cfg["margin"]["margin"]  # 超参数，可调
                    sim_pos = F.cosine_similarity(lora_feat_cls, graph_feat, dim=1)  # [B]
                    sim_neg = F.cosine_similarity(lora_feat_cls, neg_graph_feat, dim=1)  # [B]

                    # Triplet loss: max(0, margin + sim_neg - sim_pos)
                    l_graph_neg = F.relu(margin + sim_neg - sim_pos).mean()
                else:
                    if cfg['train']["l_neg_type"].lower() != "bce":
                        print(f"{cfg['train']['l_neg_type']} is invalid, use BCE default." )
                    # 加 L_graph_neg (BCE 对比)
                    sim_pos = F.cosine_similarity(lora_feat_cls, graph_feat, dim=1)  # [B]
                    sim_neg = F.cosine_similarity(lora_feat_cls, neg_graph_feat, dim=1)  # [B]
                    l_graph_neg = F.binary_cross_entropy_with_logits(sim_pos - sim_neg, torch.ones_like(sim_pos))


        # 3) 在 GPU/autocast 中计算主损失
        with amp.autocast(device_type="cuda", enabled=(device.type.startswith("cuda")), dtype=torch.bfloat16):
            outputs = model({"image": images, "text_input": questions, "text_output": answers})
            main_loss = outputs.get("loss")
            
            loss = 0
            loss += main_loss

        if cfg["train"]["use_graph_encoder"]:
            if cfg["train"]["use_l_graph"]:
                loss += cfg["train"]["lambda_g"] * l_graph
            if cfg["train"]["use_l_graph_neg"]:
                loss += cfg["train"]["lambda_n"] * l_graph_neg
        
        loss = loss / accumulation_steps
        scaler.scale(loss).backward()
        # backward / step
        if (batch_idx + 1) % accumulation_steps == 0 or batch_idx == len(dataloader)-1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(graph_encoder.parameters()), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()


        batch_bar.set_postfix(loss=f"{loss.item():.4f}")
        loss_scalars = {'total_loss': loss.item()}
        loss_scalars["main_loss"] = main_loss.item() / accumulation_steps
        if cfg['train']["use_graph_encoder"]:
            if cfg["train"]["use_l_graph"]:
                loss_scalars["l_graph"] = l_graph.item() / accumulation_steps
            if cfg["train"]["use_l_graph_neg"]:
                loss_scalars["l_graph_neg"] = l_graph_neg.item() / accumulation_steps

        writer.add_scalars('Loss', loss_scalars, epoch * len(dataloader) + batch_idx)

    # 每 epoch 保存一次简单 checkpoint（可按需修改）
    # 将时间戳转换为本地时间

    ckpt_dir = f"checkpoint_glora_epoch_{epoch}_{formatted_time}"
    os.makedirs(ckpt_dir, exist_ok=True)
    model.Qformer.save_pretrained(ckpt_dir)
    torch.save(graph_encoder.state_dict(), os.path.join(ckpt_dir, 'graph_encoder.pth'))
    print(f"Saved checkpoint {ckpt_dir}")

writer.close()