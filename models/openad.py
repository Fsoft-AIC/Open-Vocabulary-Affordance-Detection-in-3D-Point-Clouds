import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder:
    """Encode texts with the frozen text encoder of CLIP ViT-B/32.

    The features of each text are computed only once. The encoder is loaded at the first use, and it is not part
    of the checkpoints.
    """
    dim = 512

    def __init__(self):
        self.model = None
        self.cache = {}

    def load(self):
        # the weights of OpenAI need the variant of the architecture with QuickGELU
        name = "ViT-B-32-quickgelu"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):  # keep the random state of the training
            self.model = open_clip.create_model(name, pretrained="openai", device='cuda').eval()
        self.tokenizer = open_clip.get_tokenizer(name)

    @torch.no_grad()
    def __call__(self, texts):
        """Return the features of a list of strings, size [number of texts, dim]."""
        new_texts = [text for text in texts if text not in self.cache]
        if new_texts:
            if self.model is None:
                self.load()
            features = self.model.encode_text(self.tokenizer(new_texts).cuda())
            self.cache.update(zip(new_texts, features.float()))
        return torch.stack([self.cache[text] for text in texts])


class OpenAD(nn.Module):
    """Label each point with the text whose feature is the most similar to the feature of the point.

    The backbones implement `point_features`, and `sample_points` if they use farthest point sampling.
    """
    def __init__(self):
        super().__init__()
        self.text_encoder = TextEncoder()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def sample_points(self, xyz):
        """Return the samplings of the point clouds that the backbone needs, as a list of indices."""
        return []

    def forward(self, xyz, affordances, samples=None):
        """
        Args:
            xyz: point clouds, size [B, N, 3]
            affordances: list of C texts
            samples: result of `sample_points`, computed here if not given

        Returns:
            log-probabilities of the affordances for each point, size [B, C, N]
        """
        if samples is None:
            samples = self.sample_points(xyz)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            point_features = self.point_features(xyz.transpose(1, 2), *samples)     # [B, D, N]
        text_features = self.text_encoder(affordances)      # [C, D]
        cosine_similarity = F.normalize(text_features, dim=1) @ F.normalize(point_features.float(), dim=1)
        return F.log_softmax(self.logit_scale * cosine_similarity, dim=1)
