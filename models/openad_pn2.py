import torch
import torch.nn as nn

from .openad import OpenAD
from .pointnet_util import (
    PointNetFeaturePropagation,
    PointNetSetAbstractionAll,
    PointNetSetAbstractionMsg,
    farthest_point_sample,
    index_points,
)


def weights_init(m):
    """Initialize the 2D convolutions of PointNet++."""
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class OpenAD_PN2(OpenAD):
    """OpenAD with the PointNet++ backbone."""
    def __init__(self):
        super().__init__()
        self.sa1 = PointNetSetAbstractionMsg(radius_list=[0.1, 0.2, 0.4], nsample_list=[32, 64, 128],
                                             in_channel=3, mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(radius_list=[0.4, 0.8], nsample_list=[64, 128],
                                             in_channel=320, mlp_list=[[128, 128, 256], [128, 196, 256]])
        self.sa3 = PointNetSetAbstractionAll(in_channel=512 + 3, mlp=[256, 512, 1024])

        self.fp3 = PointNetFeaturePropagation(in_channel=1536, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=576, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=134, mlp=[128, 128])

        self.conv1 = nn.Conv1d(128, self.text_encoder.dim, 1)
        self.bn1 = nn.BatchNorm1d(self.text_encoder.dim)
        self.apply(weights_init)

    @torch.no_grad()
    def sample_points(self, xyz):
        """Farthest point sampling for sa1 and sa2, size [B, 512] and [B, 128]."""
        idx1 = farthest_point_sample(xyz, 512)
        return [idx1, farthest_point_sample(index_points(xyz, idx1), 128)]

    def point_features(self, xyz, fps_idx1, fps_idx2):
        # Set abstraction layers. The positions are also the input features.
        l1_xyz, l1_points = self.sa1(xyz, xyz, fps_idx1)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points, fps_idx2)
        l3_points = self.sa3(l2_xyz, l2_points)

        # Feature propagation layers
        l2_points = self.fp3(l2_xyz, None, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, torch.cat([xyz, xyz], dim=1), l1_points)
        return self.bn1(self.conv1(l0_points))
