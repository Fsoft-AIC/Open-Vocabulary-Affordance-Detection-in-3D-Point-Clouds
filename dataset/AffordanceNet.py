import pickle
from os.path import join as opj

import numpy as np
import torch


class AffordNetDataset:
    """3D AffordanceNet with one affordance label per point.

    The point clouds are centered and scaled to the unit sphere. All data are kept on the GPU, so no loading
    processes are needed.
    """
    def __init__(self, data_root, split, partial=False):
        """
        Args:
            data_root (str): folder of the data files
            split (str): "train" or "val"
            partial (bool): use the partial views of each object instead of its full shape
        """
        with open(opj(data_root, f"{'partial_view' if partial else 'full_shape'}_{split}_data.pkl"), 'rb') as f:
            shapes = pickle.load(f)
        clouds = [view for shape in shapes for view in (shape["partial"].values() if partial else [shape["full_shape"]])]
        self.labels = torch.from_numpy(np.stack([cloud["label"] for cloud in clouds]).squeeze(-1)).cuda()   # [S, 2048]
        xyz = torch.from_numpy(np.stack([cloud["coordinate"] for cloud in clouds]).astype(np.float32)).cuda()
        xyz -= xyz.mean(dim=1, keepdim=True)
        self.xyz = xyz / xyz.norm(dim=2).amax(dim=1)[:, None, None]     # [S, 2048, 3]

    def __len__(self):
        return len(self.xyz)

    def class_weights(self, num_classes):
        """Weights of the classes in the loss, which are larger for rare affordances."""
        counts = torch.bincount(self.labels.flatten(), minlength=num_classes)
        return (counts.max() / counts) ** (1 / 3)

    def batches(self, batch_size, sample_points, shuffle=False, drop_last=False, num_batches_to_sample=64):
        """Iterate over batches of point clouds, labels and point samplings.

        `sample_points` is the sampling function of the model. It takes about as long for many point clouds as for a
        few, so it is applied to many batches at once.
        """
        order = torch.randperm(len(self)) if shuffle else torch.arange(len(self))
        if drop_last:
            order = order[:len(self) // batch_size * batch_size]
        for indices in order.cuda().split(num_batches_to_sample * batch_size):
            xyz, labels = self.xyz[indices], self.labels[indices]
            data = [xyz, labels, *sample_points(xyz)]
            for xyz, labels, *samples in zip(*[x.split(batch_size) for x in data]):
                yield xyz, labels, samples
