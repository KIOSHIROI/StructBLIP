        
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
import torch.nn.functional as F

from torch_geometric.nn import GATConv  # or RGATConv for rels
import torch.nn.functional as F

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class GATEncoder(nn.Module):
    def __init__(self, in_dim=768, out_dim=768, hidden_dim=512, num_relations=128, heads=8, use_clip_emb=False):
        super().__init__()
        self.use_clip_emb = use_clip_emb
        # edge_dim: CLIP emb (512) + Embedding (num_relations) -> 融合后维度
        if use_clip_emb:
            edge_dim = 512 + num_relations  # CLIP编码 + Embedding
        else:
            edge_dim = num_relations  # 只用 Embedding
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, edge_dim=edge_dim)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, edge_dim=edge_dim)
        self.num_relations = num_relations
        self.edge_emb = nn.Embedding(num_relations, num_relations)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # 如果没有节点，返回零向量（长度为 out_dim）
        if x is None or x.numel() == 0 or x.size(0) == 0:
            print(f"Warning: x is None or empty, returning zeros")
            return torch.zeros(self.conv2.out_channels, device=x.device if x is not None else "cpu")

        # 处理 edge_index 不合法的情况：构造自环
        if edge_index is None or edge_index.numel() == 0 or edge_index.ndim != 2 or edge_index.size(1) == 0:
            print(f"Warning: edge_index is None or empty, constructing self-loop")
            num_nodes = x.size(0)
            edge_index = torch.arange(num_nodes, device=x.device).repeat(2, 1)

        # 尝试使 conv 层的参数与输入 x 的 dtype/device 一致
        # 在 GPU 上可以把权重转为 half；在 CPU 上如果输入为 float16，则回退为 float32（CPU 对 float16 支持有限）
        target_device = x.device
        target_dtype = x.dtype
        if target_device.type == 'cpu' and target_dtype == torch.float16:
            # 避免在 CPU 上使用 float16 导致不支持或性能失败，回退到 float32
            x = x.to(torch.float32)
            target_dtype = torch.float32
        try:
            p = next(self.conv1.parameters())
            # 只有在参数 dtype/device 与目标不一致时才执行 .to()（开销较大）
            if p.dtype != target_dtype or p.device != target_device:
                # 把整个模块参数移动到目标 dtype/device
                self.conv1.to(device=target_device, dtype=target_dtype)
                self.conv2.to(device=target_device, dtype=target_dtype)
        except StopIteration:
            print(f"Error: no parameters found in conv1")
                # edge_type / relation ids: 优先使用 data.edge_label_ids，如果没有则全为 0
        edge_type = getattr(data, "edge_label_ids", None)
        
        print(edge_type)


        if edge_type is None:
            print(f"Warning: edge_type is None or empty, using zeros")
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)
        else:
            # ensure dtype long and device matches
            if edge_type.device != x.device:
                edge_type = edge_type.to(x.device)
            if edge_type.dtype != torch.long:
                edge_type = edge_type.long()

        # 如果实际 relation id 超出初始化的 num_relations，给出提醒（不会自动扩展）
        max_rel = int(edge_type.max().item()) if edge_type.numel() > 0 else 0
        if max_rel >= self.num_relations:
            print(f"Warning: max_rel ({max_rel}) >= num_relations ({self.num_relations}), clipping to {self.num_relations-1}")
            # 简短提示，避免程序中断；如果确实发生，请在创建 GraphEncoder 时传入更大的 num_relations
            # 这里把超出 id clip 到 num_relations-1，保留运行（但会丢失部分区分信息）
            edge_type = torch.clamp(edge_type, max=self.num_relations-1)
        
        # 构建 edge_attr: 结合 CLIP 编码和 Embedding
        edge_emb_id = self.edge_emb(edge_type)  # shape [num_edges, num_relations]
        
        if self.use_clip_emb:
            # 尝试使用 CLIP 编码的 edge_label_emb
            edge_label_emb = getattr(data, "edge_label_emb", None)
            if edge_label_emb is not None and edge_label_emb.numel() > 0:
                # 确保 device 和 dtype 匹配
                if edge_label_emb.device != x.device:
                    edge_label_emb = edge_label_emb.to(x.device)
                if edge_label_emb.dtype != x.dtype:
                    edge_label_emb = edge_label_emb.to(x.dtype)
                # 融合: CLIP编码 [E, 512] + Embedding [E, num_relations] -> [E, 512+num_relations]
                edge_attr = torch.cat([edge_label_emb, edge_emb_id], dim=1)  # [E, 512+num_relations]
            else:
                # 如果没有 CLIP 编码，只用 Embedding（补零）
                zero_clip = torch.zeros(edge_index.size(1), 512, device=x.device, dtype=x.dtype)
                edge_attr = torch.cat([zero_clip, edge_emb_id], dim=1)  # [E, 512+num_relations]
        else:
            # 只用 Embedding（向后兼容）
            edge_attr = edge_emb_id  # [E, num_relations]

        x = torch.relu(self.conv1(x, edge_index, edge_attr))
        x = self.conv2(x, edge_index, edge_attr)

        # 返回图级表示（节点均匀平均）
        return x.mean(dim=0)