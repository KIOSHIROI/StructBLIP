import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

class GCNEncoder(nn.Module):
    def __init__(self, in_dim=768, out_dim=768, is_nat=False):
        super().__init__()
        self.conv1 = GCNConv(in_dim, 512)
        self.conv2 = GCNConv(512, out_dim)
        if is_nat:
            pass  # placeholder

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # 如果没有节点，返回零向量（长度为 out_dim）
        if x is None or x.numel() == 0 or x.size(0) == 0:
            return torch.zeros(self.conv2.out_channels, device=x.device if x is not None else "cpu")

        # 处理 edge_index 不合法的情况：构造自环
        if edge_index is None or edge_index.numel() == 0 or edge_index.ndim != 2 or edge_index.size(1) == 0:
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
            pass

        # 🧩 GCNConv
        x = torch.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x.mean(dim=0)
