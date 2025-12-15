"""
Graph-LoRA 数据处理脚本：为每个图片提供匹配的图信息。
- 提取 GQA sample scenes 中的对象和关系。
- 用 CLIP 编码节点名称 (name + attributes) 为节点特征。
- 生成 edge_index 和 edge_labels (关系字符串)。
- 缓存 CLIP 编码以加速。
- 支持保存为 JSON 或 PKL 格式（默认 JSON，更易读且跨平台）。
- 额外生成负样本 graphs (扰动 20% 关系)。
"""

import json
import random
from tqdm.auto import tqdm
import clip
import torch
import torch.nn as nn
from torch_geometric.data import Data

random.seed(42)

# 设备：优先使用 GPU，但所有 tensor 保存为 CPU 以避免加载时 OOM
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device for computation:", device)

# load CLIP text encoder
model, _ = clip.load("ViT-B/32", device=device)
model.eval()

# 全局 projector (CLIP dim 512 -> target 768)，放到 device
PROJECTOR_OUT = 768
projector = nn.Linear(512, PROJECTOR_OUT).to(device)

# 读取 scenes（假设文件在工作目录）
with open("gqa_sample_scenes.json", "r") as f:
    sample_scenes = json.load(f)

# 缓存机制：避免对大量重复的 label/name 重复编码
_text_cache = {}

def _encode_texts_clip(texts, batch_size=256):
    """
    texts: list[str]
    返回 CPU tensor shape (len(texts), clip_dim)
    使用缓存，批量 tokenize 并在 device 上运行 CLIP，然后转回 CPU。
    """
    out_feats = [None] * len(texts)
    to_encode = []
    to_idx = []
    for i, t in enumerate(texts):
        if t in _text_cache:
            out_feats[i] = _text_cache[t]
        else:
            to_encode.append(t)
            to_idx.append(i)
    if to_encode:
        # batch 切分
        for b in range(0, len(to_encode), batch_size):
            chunk = to_encode[b : b + batch_size]
            tokenized = clip.tokenize(chunk).to(device)
            with torch.no_grad():
                feats = model.encode_text(tokenized)  # on device, dtype may be float16 on CUDA
            feats_cpu = feats.detach().cpu()
            for j, f in enumerate(feats_cpu):
                idx = to_idx[b + j]
                _text_cache[texts[idx]] = f
                out_feats[idx] = f
    # 对于仍然为 None 的（理论上不会），填 0 向量
    clip_dim = _text_cache[list(_text_cache.keys())[0]].shape[0] if _text_cache else 512
    for i in range(len(out_feats)):
        if out_feats[i] is None:
            out_feats[i] = torch.zeros((clip_dim,), dtype=torch.float32)
    return torch.stack(out_feats)  # CPU tensor

def build_graph_for_image(image_id, scenes, projector):
    """
    返回 Data:
      - x: node features (CPU tensor [N, PROJECTOR_OUT])
      - edge_index: long tensor ([2, E]) on CPU
      - edge_labels: list[str] (原始 predicate 字符串)
      - obj_ids, names: 辅助信息
    """
    scene = scenes[image_id]
    objects = scene.get("objects", {}) or {}
    obj_keys = list(objects.keys())

    # node names (name + attributes)
    node_names = []
    for oid in obj_keys:
        o = objects[oid]
        name = o.get("name", "")
        attrs = " ".join(o.get("attributes", []))
        node_names.append((name + " " + attrs).strip() or "object")

    if len(node_names) == 0:
        # empty graph
        return Data(x=torch.empty((0, PROJECTOR_OUT)), edge_index=torch.empty((2, 0), dtype=torch.long),
                    names=node_names, obj_ids=obj_keys, edge_labels=[])

    # 1) CLIP encode node names (使用缓存，结果为 CPU tensor [N, clip_dim])
    node_feats_clip_cpu = _encode_texts_clip(node_names)  # CPU
    # 2) 把 clip feats 移到 device，确保 dtype 与 projector 匹配
    node_feats = node_feats_clip_cpu.to(device)
    if projector.weight.dtype != node_feats.dtype:
        projector = projector.to(dtype=node_feats.dtype)
    # 3) 投影到目标维度（在 device 上），然后转回 CPU
    with torch.no_grad():
        node_feats_proj = projector(node_feats)
    node_feats = node_feats_proj.detach().cpu()  # 保存为 CPU

    # build edges and collect predicate strings
    id2idx = {k: i for i, k in enumerate(obj_keys)}
    edge_list = []
    edge_labels = []
    for subj_id, subj in objects.items():
        rels = subj.get("relations", []) or []
        for rel in rels:
            # 根据 scene_example.json，rel 是字典，包含 "object" 和 "name" 字段
            target_id = rel.get("object")
            predicate = rel.get("name")
            if target_id is None or predicate is None:
                continue
            target_id = str(target_id)
            if target_id in id2idx:
                s = id2idx[str(subj_id)]
                t = id2idx[target_id]
                edge_list.append([s, t])
                edge_labels.append(str(predicate))

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous() if edge_list else torch.empty((2, 0), dtype=torch.long)

    return Data(x=node_feats, edge_index=edge_index, names=node_names, obj_ids=obj_keys, edge_labels=edge_labels)

def graph_to_dict(graph):
    """将 Data 对象转换为可 JSON 序列化的字典"""
    # 安全地获取属性，如果不存在则使用默认值
    edge_label_ids = getattr(graph, "edge_label_ids", None)
    edge_label_emb = getattr(graph, "edge_label_emb", None)
    
    return {
        "x": graph.x.tolist() if graph.x.numel() > 0 else [],
        "edge_index": graph.edge_index.tolist() if graph.edge_index.numel() > 0 else [],
        "edge_labels": getattr(graph, "edge_labels", []),
        "edge_label_ids": edge_label_ids.tolist() if edge_label_ids is not None and edge_label_ids.numel() > 0 else [],
        "edge_label_emb": edge_label_emb.tolist() if edge_label_emb is not None and edge_label_emb.numel() > 0 else [],
        "names": getattr(graph, "names", []),
        "obj_ids": getattr(graph, "obj_ids", []),
    }

def dict_to_graph(data_dict):
    """将字典转换回 Data 对象"""
    g = Data()
    g.x = torch.tensor(data_dict["x"], dtype=torch.float32) if data_dict["x"] else torch.empty((0, PROJECTOR_OUT))
    g.edge_index = torch.tensor(data_dict["edge_index"], dtype=torch.long) if data_dict["edge_index"] else torch.empty((2, 0), dtype=torch.long)
    if len(g.edge_index.shape) == 2 and g.edge_index.shape[0] != 2:
        g.edge_index = g.edge_index.t()
    g.edge_labels = data_dict.get("edge_labels", [])
    g.edge_label_ids = torch.tensor(data_dict["edge_label_ids"], dtype=torch.long) if data_dict.get("edge_label_ids") else torch.empty((0,), dtype=torch.long)
    g.edge_label_emb = torch.tensor(data_dict["edge_label_emb"], dtype=torch.float32) if data_dict.get("edge_label_emb") else torch.empty((0, 512))
    g.names = data_dict.get("names", [])
    g.obj_ids = data_dict.get("obj_ids", [])
    return g

def save_graphs(out_file="sample_graphs.json", map_json="edge_label_map.json", use_json=True):
    # build graphs and collect labels
    graphs = {}
    all_labels = set()
    for img_id in tqdm(list(sample_scenes.keys()), desc="build graphs"):
        g = build_graph_for_image(img_id, sample_scenes, projector)
        graphs[img_id] = g
        labels = getattr(g, "edge_labels", []) or []
        all_labels.update(labels)

    # label -> id (0 reserved for None)
    label_list = sorted(all_labels)
    label_to_idx = {"<NONE>": 0}
    for i, lab in enumerate(label_list, start=1):
        label_to_idx[lab] = i

    # encode label texts via CLIP (batch on device) and move to CPU
    label_texts = ["<NONE>"] + label_list
    if len(label_texts) > 0:
        tokenized = clip.tokenize(label_texts).to(device)
        with torch.no_grad():
            label_feats = model.encode_text(tokenized).detach().cpu()
    else:
        label_feats = torch.empty((0, 512))

    # convert per-graph labels -> ids and add embeddings, ensure CPU tensors
    for img_id, g in tqdm(graphs.items(), desc="convert labels to ids"):
        labels = getattr(g, "edge_labels", []) or []
        label_ids = [label_to_idx.get(l, 0) for l in labels]
        g.edge_label_ids = torch.tensor(label_ids, dtype=torch.long) if label_ids else torch.empty((0,), dtype=torch.long)
        if g.edge_label_ids.numel() > 0:
            # label_feats is CPU; index by label ids
            g.edge_label_emb = label_feats[g.edge_label_ids]
        else:
            g.edge_label_emb = torch.empty((0, label_feats.size(1)), dtype=label_feats.dtype)

        # ensure node feats and edge_index are on CPU
        if isinstance(g.x, torch.Tensor) and g.x.device.type != "cpu":
            g.x = g.x.cpu()
        if isinstance(g.edge_index, torch.Tensor) and g.edge_index.device.type != "cpu":
            g.edge_index = g.edge_index.cpu()

        graphs[img_id] = g

    # save graphs and mapping (all tensors are CPU)
    if use_json:
        # 转换为 JSON 格式
        graphs_dict = {img_id: graph_to_dict(g) for img_id, g in graphs.items()}
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(graphs_dict, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(graphs)} graphs -> {out_file} (JSON format)")
    else:
        # 保存为 PKL 格式
        torch.save(graphs, out_file)
        print(f"Saved {len(graphs)} graphs -> {out_file} (PKL format)")
    
    with open(map_json, "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, ensure_ascii=False, indent=2)
    print(f"Saved label mapping -> {map_json}")

    # 生成负样本 (扰动 20% 关系)
    # 注意：relations 在每个 object 内部，不在 scene 顶层
    neg_scenes = {}
    for img_id in sample_scenes:
        scene = sample_scenes[img_id].copy()
        neg_objects = {}
        for oid, obj in scene["objects"].items():
            neg_obj = obj.copy()
            neg_rels = []
            for rel in obj.get("relations", []):
                neg_rel = rel.copy()
                if random.random() < 0.2:  # 20% 扰动
                    # 随机换关系类型
                    neg_rel["name"] = random.choice(['on', 'under', 'near', 'behind', 'with', 'of', 'to the left of', 'to the right of', 'wearing', 'holding', 'carrying'])
                neg_rels.append(neg_rel)
            neg_obj["relations"] = neg_rels
            neg_objects[oid] = neg_obj
        neg_scenes[img_id] = {"objects": neg_objects, "width": scene.get("width"), "height": scene.get("height"), "location": scene.get("location")}

    # 生成负graphs
    neg_graphs = {}
    for img_id in tqdm(neg_scenes, desc="build negative graphs"):
        neg_graphs[img_id] = build_graph_for_image(img_id, neg_scenes, projector)

    # 为负样本图也添加 edge_label_ids 和 edge_label_emb（使用相同的 label_to_idx 和 label_feats）
    for img_id, g in tqdm(neg_graphs.items(), desc="convert negative graph labels to ids"):
        labels = getattr(g, "edge_labels", []) or []
        label_ids = [label_to_idx.get(l, 0) for l in labels]
        g.edge_label_ids = torch.tensor(label_ids, dtype=torch.long) if label_ids else torch.empty((0,), dtype=torch.long)
        if g.edge_label_ids.numel() > 0:
            g.edge_label_emb = label_feats[g.edge_label_ids]
        else:
            g.edge_label_emb = torch.empty((0, label_feats.size(1)), dtype=label_feats.dtype)
        
        # ensure node feats and edge_index are on CPU
        if isinstance(g.x, torch.Tensor) and g.x.device.type != "cpu":
            g.x = g.x.cpu()
        if isinstance(g.edge_index, torch.Tensor) and g.edge_index.device.type != "cpu":
            g.edge_index = g.edge_index.cpu()

    # 保存负样本
    neg_out_file = out_file.replace(".json", "_neg.json") if use_json else out_file.replace(".pkl", "_neg.pkl")
    if use_json:
        neg_graphs_dict = {img_id: graph_to_dict(g) for img_id, g in neg_graphs.items()}
        with open(neg_out_file, "w", encoding="utf-8") as f:
            json.dump(neg_graphs_dict, f, ensure_ascii=False, indent=2)
        print(f"Generated {neg_out_file} with {len(neg_graphs)} negative graphs (JSON format).")
    else:
        torch.save(neg_graphs, neg_out_file)
        print(f"Generated {neg_out_file} with {len(neg_graphs)} negative graphs (PKL format).")

if __name__ == "__main__":
    # 默认使用 JSON 格式（更易读、跨平台）
    # 如需使用 PKL，设置 use_json=False
    save_graphs(out_file="sample_graphs.json", use_json=False)