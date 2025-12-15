import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool

class GATv2Encoder(nn.Module):
    def __init__(self, input_dim=1028, hidden_dim=768, output_dim=768, edge_dim=512):
        super().__init__()
        
        # 1. 特征投影层 (Feature Projection)
        # 将 [Name(512) + Attr(512) + Box(4)] 融合并降维
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # 2. 边特征投影层 (Edge Projection)
        # 将 Edge CLIP embedding 映射到适合 GAT 的维度
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU()
        )

        # 3. GAT Layers
        # 注意：在这里传入 edge_dim 参数
        self.gat1 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=edge_dim, concat=True)
        self.gat2 = GATv2Conv(hidden_dim, output_dim, heads=1, edge_dim=edge_dim, concat=False)

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        if x.size(0) == 0:
        # 🔥 如果没有节点，返回一个与输出维度匹配的零向量
            return torch.zeros((1, self.out_channels), device=x.device)
        batch = data.batch if hasattr(data, 'batch') else None

        # A. 投影特征
        x = self.feature_proj(x)         # [N, 1028] -> [N, 768]
        edge_attr = self.edge_proj(edge_attr) # [E, 512] -> [E, 512]

        # B. 图卷积
        x = self.gat1(x, edge_index, edge_attr=edge_attr)
        x = torch.relu(x)
        x = self.gat2(x, edge_index, edge_attr=edge_attr)
        
        # x 现在是更新后的节点特征
        
        # C. (可选) 获取整张图的 Embedding
        if batch is not None:
            graph_emb = global_mean_pool(x, batch)
            return graph_emb, x
        graph_emb = x.mean(dim=0)
        return graph_emb

# 使用示例
# model = GQA_GATEncoder()
# out_graph, out_nodes = model(data)