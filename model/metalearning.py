"""Meta-Learning baseline: the same adaptation as UUDM, with small convolutional encoders instead of the U-Nets.

    python metalearning.py --experiment rq1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import run
from uudm import MetaLearner, MetaTrainer, allocate


def _encoder():
    return [nn.Conv2d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(), nn.AdaptiveAvgPool2d((8, 8))]


class SupportFeatures(nn.Module):
    """layers [91, 64, 64] -> H [1, 91, 128]."""

    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(*_encoder())
        self.encoder_fc = nn.Linear(32 * 8 * 8, hidden)

    def forward(self, layers):
        return F.relu(self.encoder_fc(self.encoder(layers.unsqueeze(1)).flatten(1))).unsqueeze(0)


class SupportHead(nn.Module):
    """Channel weights from the mean feature vector of the layers; district scores from the weighted features."""

    def __init__(self, n_layers, n_gu, hidden=128):
        super().__init__()
        self.importance_fc1 = nn.Linear(hidden, 256)
        self.importance_fc2 = nn.Linear(256, n_layers)
        self.gu_fc1 = nn.Linear(hidden * n_layers, 512)
        self.gu_fc2 = nn.Linear(512, n_gu)

    def forward(self, H):
        w = F.softmax(self.importance_fc2(F.relu(self.importance_fc1(H.mean(1)))), dim=-1)
        return w, self.gu_fc2(F.relu(self.gu_fc1((H * w.unsqueeze(-1)).flatten(1))))


class QueryNetwork(nn.Module):
    def __init__(self, data, hidden=128):
        super().__init__()
        n_layers = len(data.layers)
        self.gu_encoder = nn.Sequential(*_encoder(), nn.Flatten(), nn.Linear(32 * 8 * 8, hidden))
        self.feature_combiner = nn.Sequential(
            nn.Linear(hidden + n_layers, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, hidden))
        self.gu_embeddings = nn.Parameter(torch.randn(data.n_gu, hidden) * 0.01)
        self.dong_embeddings = nn.Parameter(torch.randn(data.n_dong, hidden) * 0.01)
        self.pattern_scorer = nn.Sequential(nn.Linear(n_layers * 2, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.groups = data.groups

    def forward(self, heatmap, gu, w, patterns):
        B, N = len(gu), len(patterns)
        spatial = self.feature_combiner(torch.cat([self.gu_encoder(heatmap), w], dim=-1))
        similarity = torch.zeros(B, N, device=gu.device)
        for g, members in enumerate(self.groups):
            similarity[:, members] = (spatial + self.gu_embeddings[g]) @ self.dong_embeddings[members].t()
        score = self.pattern_scorer(torch.cat([w.unsqueeze(1).expand(B, N, -1),
                                               patterns.unsqueeze(0).expand(B, -1, -1)], dim=-1)).squeeze(-1)
        return allocate(similarity * (1 + 0.3 * score), gu, self.groups)


class MetaLearning(MetaLearner):
    ADAPTED = ("importance_fc1.", "importance_fc2.")

    def __init__(self, data):
        super().__init__(data)
        self.support_features = SupportFeatures()
        self.support_head = SupportHead(len(data.layers), data.n_gu)
        self.query_network = QueryNetwork(data)

    def query(self, gu, heatmap, w):
        return self.query_network(heatmap, gu, w, self.patterns)


class MetaLearningTrainer(MetaTrainer):
    MODEL = MetaLearning


if __name__ == "__main__":
    run({"meta_learning": MetaLearningTrainer}, __doc__)
