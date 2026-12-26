import torch
import torch.nn as nn

from .openad import OpenAD
from .pointnet_util import index_points, square_distance


def get_graph_feature(x, k):
    """Edge features of each point and its k nearest neighbors, size [B, D, N] -> [B, 2D, N, k]."""
    x = x.transpose(1, 2)
    idx = square_distance(x, x).topk(k, dim=-1, largest=False)[1]
    neighbors = index_points(x, idx)    # [B, N, k, D]
    center = x[:, :, None].expand_as(neighbors)
    return torch.cat((neighbors - center, center), dim=3).permute(0, 3, 1, 2)


def conv_block(in_channel, out_channel, dim):
    conv, bn = {0: (nn.Linear, nn.BatchNorm1d), 1: (nn.Conv1d, nn.BatchNorm1d), 2: (nn.Conv2d, nn.BatchNorm2d)}[dim]
    size = () if dim == 0 else (1,)
    return nn.Sequential(conv(in_channel, out_channel, *size, bias=False), bn(out_channel), nn.LeakyReLU(0.2))


class TransformNet(nn.Module):
    """Predict a 3x3 matrix that aligns the point cloud."""
    def __init__(self):
        super().__init__()
        self.edge_conv = nn.Sequential(conv_block(6, 64, 2), conv_block(64, 128, 2))
        self.point_conv = conv_block(128, 1024, 1)
        self.linear = nn.Sequential(conv_block(1024, 512, 0), conv_block(512, 256, 0))
        self.transform = nn.Linear(256, 9)
        nn.init.zeros_(self.transform.weight)
        nn.init.eye_(self.transform.bias.view(3, 3))

    def forward(self, x):
        x = self.edge_conv(x).max(dim=-1)[0]      # [B, 128, N]
        x = self.point_conv(x).max(dim=-1)[0]     # [B, 1024]
        return self.transform(self.linear(x)).view(-1, 3, 3)


class OpenAD_DGCNN(OpenAD):
    """OpenAD with the DGCNN backbone."""
    def __init__(self, k=40, emb_dims=1024):
        super().__init__()
        self.k = k
        self.transform_net = TransformNet()
        self.edge_conv1 = nn.Sequential(conv_block(6, 64, 2), conv_block(64, 64, 2))
        self.edge_conv2 = nn.Sequential(conv_block(128, 64, 2), conv_block(64, 64, 2))
        self.edge_conv3 = conv_block(128, 64, 2)
        self.global_conv = conv_block(192, emb_dims, 1)
        self.point_conv = conv_block(emb_dims + 192, 256, 1)
        self.out_conv = nn.Sequential(nn.Conv1d(256, self.text_encoder.dim, 1), nn.BatchNorm1d(self.text_encoder.dim))

    def point_features(self, xyz):
        transform = self.transform_net(get_graph_feature(xyz, self.k))
        x = (xyz.transpose(1, 2) @ transform).transpose(1, 2)
        x1 = self.edge_conv1(get_graph_feature(x, self.k)).max(dim=-1)[0]
        x2 = self.edge_conv2(get_graph_feature(x1, self.k)).max(dim=-1)[0]
        x3 = self.edge_conv3(get_graph_feature(x2, self.k)).max(dim=-1)[0]
        x = torch.cat((x1, x2, x3), dim=1)      # [B, 192, N]
        global_feature = self.global_conv(x).max(dim=-1, keepdim=True)[0].expand(-1, -1, x.shape[2])
        return self.out_conv(self.point_conv(torch.cat((global_feature, x), dim=1)))
