        
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class GATEncoder(nn.Module):
    def __init__(self, in_dim=768, out_dim=768, hidden_dim=512, num_relations=128, heads=8):
        super().__init__()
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

        edge_type = getattr(data, "edge_label_ids", None)
        
        if edge_type is None:
            print(f"Warning: edge_type is None or empty, using zeros")
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)


        # 如果实际 relation id 超出初始化的 num_relations，给出提醒（不会自动扩展）
        max_rel = int(edge_type.max().item()) if edge_type.numel() > 0 else 0
        if max_rel >= self.num_relations:
            print(f"Warning: max_rel ({max_rel}) >= num_relations ({self.num_relations}), clipping to {self.num_relations-1}")
            # 简短提示，避免程序中断；如果确实发生，请在创建 GraphEncoder 时传入更大的 num_relations
            # 这里把超出 id clip 到 num_relations-1，保留运行（但会丢失部分区分信息）
            edge_type = torch.clamp(edge_type, max=self.num_relations-1)
        
        # 构建 edge_attr: 结合 CLIP 编码和 Embedding
        edge_emb_id = self.edge_emb(edge_type)  # shape [num_edges, num_relations]
        
        edge_attr = edge_emb_id  # [E, num_relations]

        x = torch.relu(self.conv1(x, edge_index, edge_attr))
        x = self.conv2(x, edge_index, edge_attr)
        # 返回图级表示（节点均匀平均）
        return x.mean(dim=0)