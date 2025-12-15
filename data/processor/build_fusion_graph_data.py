"""
Graph-LoRA 数据处理脚本：为每个图片提供匹配的图信息 (VG + GQA 融合版)。
- 加载 GQA sample scenes 和 VG scene graphs (data/scene_graphs.json)。
- 融合：用 GQA image IDs 为基础，VG 补 relations/attributes (优先 GQA，补充 VG)。
- 用 CLIP 编码节点名称 (name + attributes) 为节点特征。
- 生成 edge_index 和 edge_labels (关系字符串)。
- 缓存 CLIP 编码以加速。
- 保存为 sample_graphs.pkl (Data objects on CPU)。
- 额外生成负样本 graphs (扰动 20% 关系) 到 neg_graphs.pkl。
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

# 读取 GQA sample scenes（假设文件在工作目录）
with open("data/VQA/train_sceneGraphs.json", "r") as f:
    sample_scenes = json.load(f)

# 读取 VG scene graphs (data/scene_graphs.json)
vg_scene_path = "data/scene_graphs.json"
with open(vg_scene_path, "r") as f:
    vg_scenes = json.load(f)[0]

# 融合场景图：以 GQA image IDs 为基础，VG 补 relations/attributes
print("Fusing GQA + VG scenes...")
fused_scenes = {}
for img_id in tqdm(sample_scenes.keys(), desc="Fusing scenes"):
    gqa_scene = sample_scenes[img_id]
    gqa_objects = gqa_scene.get("objects", {})
    gqa_rels = gqa_scene.get("relations", [])

    # VG 场景 (如果存在)
    vg_scene = vg_scenes.get(img_id, {})
    vg_objects = vg_scene.get("objects", {})
    vg_rels = vg_scene.get("relationships", [])  # VG 用 "relationships"

    # 融合：优先 GQA objects/rels，VG 补充 (e.g., 更多 relations)
    fused_objects = gqa_objects.copy()
    fused_objects.update(vg_objects)  # VG 补对象 (if new IDs, but ID match)

    fused_rels = gqa_rels + vg_rels  # 直接补 relations (去重可选)

    fused_scenes[img_id] = {
        "objects": fused_objects,
        "relations": fused_rels
    }

print(f"Fused {len(fused_scenes)} scenes (GQA + VG).")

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
      - edge_labels: list[str|None] (原始 predicate 字符串)
      - obj_ids, names: 辅助信息
    """
    scene = scenes[image_id]
    objects = scene.get("objects", {}) or {}

    # normalize objects -> dict keyed by id
    if isinstance(objects, list):
        obj_map = {}
        for i, o in enumerate(objects):
            oid = str(o.get("objectId") or o.get("id") or i)
            obj_map[oid] = o
        objects = obj_map

    obj_keys = list(objects.keys())

    # node names (name + attributes)
    node_names = []
    for oid in obj_keys:
        o = objects[oid]
        name = (o.get("name") or "") if isinstance(o, dict) else ""
        attrs = " ".join(o.get("attributes", [])) if isinstance(o.get("attributes", []), list) else ""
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
    seen = set()
    for subj_id, subj in objects.items():
        rels = subj.get("relations", []) or []
        for rel in rels:
            if isinstance(rel, dict):
                target_id = rel.get("object") or rel.get("object_id") or rel.get("to") or rel.get("to_id")
                # 尝试常见 predicate 字段
                predicate = (rel.get("predicate") or rel.get("relation") or rel.get("name") or rel.get("label") or None)
                if predicate is not None:
                    predicate = str(predicate)
            else:
                target_id = rel
                predicate = None
            if target_id is None:
                continue
            key = (str(target_id), str(predicate))
            if key in seen:
                continue
            seen.add(key)
            if str(target_id) in id2idx:
                s = id2idx[str(subj_id)]
                t = id2idx[str(target_id)]
                edge_list.append([s, t])
                edge_labels.append(predicate)

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous() if edge_list else torch.empty((2, 0), dtype=torch.long)

    return Data(x=node_feats, edge_index=edge_index, names=node_names, obj_ids=obj_keys, edge_labels=edge_labels)

def save_as_pkl(out_pkl="fused_sample_graphs_all.pkl", map_json="fused_edge_label_map_all.json"):
    # build graphs and collect labels
    graphs = {}
    all_labels = set()
    for img_id in tqdm(list(sample_scenes.keys()), desc="build graphs"):
        g = build_graph_for_image(img_id, sample_scenes, projector)
        graphs[img_id] = g
        labels = getattr(g, "edge_labels", []) or []
        all_labels.update([l for l in labels if l is not None])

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
        label_ids = [label_to_idx.get(l, 0) if l is not None else 0 for l in labels]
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
    torch.save(graphs, out_pkl)
    with open(map_json, "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(graphs)} graphs -> {out_pkl} and mapping -> {map_json}")

    # 生成负样本 (扰动 20% 关系)
    neg_scenes = {}
    for img_id in sample_scenes:  # 用 sample_scenes
        scene = sample_scenes[img_id]  # 正scene
        neg_rels = []
        for rel in scene.get('relations', []):
            neg_rel = rel.copy()
            if random.random() < 0.2:  # 20%扰动
                # 随机换rel_type (从常见GQA rels)
                neg_rel['name'] = random.choice(['on', 'under', 'near', 'behind', 'with', 'of'])
            neg_rels.append(neg_rel)
        neg_scenes[img_id] = {'objects': scene['objects'], 'relations': neg_rels}

    # 生成负graphs
    neg_graphs = {}
    for img_id in tqdm(neg_scenes, desc="build negative graphs"):
        neg_graphs[img_id] = build_graph_for_image(img_id, neg_scenes, projector)

    torch.save(neg_graphs, 'fused_neg_graphs.pkl')
    print("Generated neg_graphs.pkl with {} negative graphs.".format(len(neg_graphs)))

if __name__ == "__main__":
    save_as_pkl()