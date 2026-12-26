import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.autocast('cuda', enabled=False)
def square_distance(src, dst):
    """Squared Euclidean distance between each pair of points, in full precision.

    Args:
        src: source points, size [B, N, C]
        dst: target points, size [B, M, C]

    Returns:
        squared distances, size [B, N, M]
    """
    src, dst = src.float(), dst.float()
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1)[:, :, None]
    dist += torch.sum(dst ** 2, -1)[:, None, :]
    return dist


def index_points(points, idx):
    """Select points by their indices.

    Args:
        points: size [B, N, C]
        idx: size [B, S] or [B, S, K]

    Returns:
        selected points, size [B, S, C] or [B, S, K, C]
    """
    batch_indices = torch.arange(len(points), device=points.device).view(-1, *[1] * (idx.dim() - 1))
    return points[batch_indices, idx]


def farthest_point_sample(xyz, npoint):
    """Farthest point sampling with a random starting point.

    Args:
        xyz: point clouds, size [B, N, 3]
        npoint: number of points to sample

    Returns:
        indices of the sampled points, size [B, npoint]
    """
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, device=xyz.device)
    farthest = torch.randint(0, N, (B,)).to(xyz.device)
    batch_indices = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest][:, None]
        distance = torch.minimum(distance, torch.sum((xyz - centroid) ** 2, -1))
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, sqrdists):
    """Find the points within a radius around each query point.

    Args:
        radius: radius of the local region
        nsample: maximum number of points in a region
        sqrdists: squared distances from the query points to all points, size [B, S, N]

    Returns:
        indices of the grouped points, size [B, S, nsample]; smaller regions are filled with their first point
    """
    N = sqrdists.shape[-1]
    group_idx = torch.arange(N, dtype=torch.int32, device=sqrdists.device).expand_as(sqrdists)
    group_idx = group_idx.masked_fill(sqrdists > radius ** 2, N).topk(nsample, dim=-1, largest=False)[0].long()
    return torch.where(group_idx == N, group_idx[:, :, :1], group_idx)


class PointNetSetAbstractionAll(nn.Module):
    """Set abstraction that groups all points into one global feature."""
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz, points):
        """
        Args:
            xyz: positions, size [B, 3, N]
            points: features, size [B, D, N]

        Returns:
            global features, size [B, D', 1]
        """
        new_points = torch.cat([xyz, points], dim=1).unsqueeze(-1)  # [B, 3+D, N, 1]
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        return torch.max(new_points, 2)[0]


class PointNetSetAbstractionMsg(nn.Module):
    """Set abstraction with multi-scale grouping."""
    def __init__(self, radius_list, nsample_list, in_channel, mlp_list):
        super().__init__()
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for mlp in mlp_list:
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points, fps_idx):
        """
        Args:
            xyz: positions, size [B, 3, N]
            points: features, size [B, D, N]
            fps_idx: indices of the farthest point sampling, size [B, S]

        Returns:
            positions of the sampled points, size [B, 3, S]
            features of the sampled points, size [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        points = points.permute(0, 2, 1)
        new_xyz = index_points(xyz, fps_idx)
        sqrdists = square_distance(new_xyz, xyz)

        new_points_list = []
        for radius, nsample, convs, bns in zip(self.radius_list, self.nsample_list, self.conv_blocks, self.bn_blocks):
            group_idx = query_ball_point(radius, nsample, sqrdists)
            grouped_xyz = index_points(xyz, group_idx) - new_xyz[:, :, None]
            grouped_points = torch.cat([index_points(points, group_idx), grouped_xyz], dim=-1)
            grouped_points = grouped_points.permute(0, 3, 2, 1)     # [B, D+3, nsample, S]
            for conv, bn in zip(convs, bns):
                grouped_points = F.relu(bn(conv(grouped_points)))
            new_points_list.append(torch.max(grouped_points, 2)[0])
        return new_xyz.permute(0, 2, 1), torch.cat(new_points_list, dim=1)


class PointNetFeaturePropagation(nn.Module):
    """Upsample the features of a sampled point cloud and combine them with the features of the full one."""
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Args:
            xyz1: positions of the points, size [B, 3, N]
            xyz2: positions of the sampled points, size [B, 3, S], not needed for a global feature (S = 1)
            points1: features of the points, size [B, D1, N]
            points2: features of the sampled points, size [B, D2, S]

        Returns:
            new features of the points, size [B, D', N]
        """
        if points2.shape[2] == 1:
            interpolated_points = points2.expand(-1, -1, points1.shape[2])
        else:
            sqrdists = square_distance(xyz1.permute(0, 2, 1), xyz2.permute(0, 2, 1))
            dists, idx = sqrdists.topk(3, dim=-1, largest=False)    # the 3 nearest sampled points, [B, N, 3]
            weight = 1.0 / (dists + 1e-8)
            weight = weight / torch.sum(weight, dim=2, keepdim=True)
            interpolated_points = torch.sum(index_points(points2.permute(0, 2, 1), idx) * weight[..., None], dim=2)
            interpolated_points = interpolated_points.permute(0, 2, 1)

        new_points = torch.cat([points1, interpolated_points], dim=1)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        return new_points
