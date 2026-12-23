"""UUDM: meta-learned channel weights (support phase) and a U-Net based allocation (query phase).

Names of the modules and the symbols of Table A.1: support_features = f, support_head.importance_net = g,
support_head.gu_reconstruction = r, query_network.{distribution_unet, spatial_features} = q,
query_network.{gu_embeddings, dong_embeddings} = E_D, E_S, query_network.pattern_matcher = p,
query_network.distribution_head = d, exp(log_inner_lr) = alpha.

    python uudm.py --experiment rq1            # five-fold cross-validation
    python uudm.py --experiment rq2 --category gas --seed 43
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from common import GRADIENT_NORM, run, set_seed

INNER_STEPS = 5           # T
SUPPORT_SCALE = 100.0     # factor of the shares in the support loss (Equation A.1)

LEARNING_RATE = 1e-3
WEIGHT_PATH_LEARNING_RATE = 1e-5     # channel feature network f and channel weight network g
WEIGHT_DECAY = 1e-4
SUPPORT_LOSS_WEIGHT = 0.3            # lambda in Equation A.3
MICRO_BATCH = 16                     # tasks for each forward pass; RQ2 accumulates two of them for each update


# ----------------------------------------------------------------------------------------------------------- U-Net
def _double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True))


class EncoderLevel(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = _double_conv(in_channels, out_channels)
        self.sample = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.double_conv(x)
        return self.sample(skip), skip


class MiniUNet(nn.Module):
    """Three encoder levels, a bottleneck and three decoder levels with skip connections, for 64 x 64 inputs."""

    def __init__(self, in_channels, out_channels, base=32):
        super().__init__()
        self.enc1 = EncoderLevel(in_channels, base)
        self.enc2 = EncoderLevel(base, base * 2)
        self.enc3 = EncoderLevel(base * 2, base * 4)
        self.bottleneck = _double_conv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _double_conv(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        x, skip1 = self.enc1(x)
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)
        x = self.bottleneck(x)
        x = self.dec3(torch.cat([self.up3(x), skip3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), skip2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), skip1], dim=1))
        return self.out_conv(x)


# --------------------------------------------------------------------------------------------------- support phase
class SupportFeatures(nn.Module):
    """f: one 128-dimensional feature vector for each raster layer. layers [91, 64, 64] -> H [1, 91, 128]."""

    def __init__(self, hidden=128):
        super().__init__()
        self.spatial_unet = MiniUNet(1, 16, base=32)
        self.spatial_encoder = nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(), nn.Linear(16 * 8 * 8, hidden))

    def forward(self, layers):
        return self.spatial_encoder(self.spatial_unet(layers.unsqueeze(1))).unsqueeze(0)


class SupportHead(nn.Module):
    """g: H -> channel weights w; r: weighted features -> scores of the districts."""

    def __init__(self, n_layers, n_gu, hidden=128):
        super().__init__()
        self.importance_net = nn.Sequential(
            nn.Linear(hidden * n_layers, 512), nn.ReLU(), nn.Identity(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, n_layers))
        self.gu_reconstruction = nn.Sequential(nn.Linear(hidden * n_layers, 512), nn.ReLU(), nn.Linear(512, n_gu))

    def forward(self, H):
        w = F.softmax(self.importance_net(H.flatten(1)), dim=-1)
        return w, self.gu_reconstruction((H * w.unsqueeze(-1)).flatten(1))


def support_loss(gu_scores, share):
    """Equation A.1, one value per task: error of the reconstructed district shares."""
    return ((SUPPORT_SCALE * (F.softmax(gu_scores, -1) - share)) ** 2).mean(-1)


# ----------------------------------------------------------------------------------------------------- query phase
class QueryNetwork(nn.Module):
    """Allocates the district values to the sub-districts, given the adapted channel weights."""

    def __init__(self, data, hidden=128):
        super().__init__()
        n_layers = len(data.layers)
        self.distribution_unet = MiniUNet(n_layers + 1, 32, base=64)
        self.spatial_features = nn.Sequential(
            nn.AdaptiveAvgPool2d((16, 16)), nn.Flatten(), nn.Linear(32 * 16 * 16, 512), nn.ReLU(), nn.Linear(512, hidden))
        self.gu_embeddings = nn.Parameter(torch.randn(data.n_gu, hidden) * 0.01)
        self.dong_embeddings = nn.Parameter(torch.randn(data.n_dong, hidden) * 0.01)
        self.pattern_matcher = nn.Sequential(
            nn.Linear(n_layers * 2, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.distribution_head = nn.Sequential(nn.Linear(hidden * 2, 256), nn.ReLU(), nn.Linear(256, hidden))
        self.groups = data.groups
        gu_of_dong = torch.empty(data.n_dong, dtype=torch.long)
        for g, members in enumerate(data.groups):
            gu_of_dong[members] = g
        self.register_buffer("gu_of_dong", gu_of_dong, persistent=False)

    def forward(self, heatmap, gu, w, layers, patterns):
        B, N = len(gu), len(self.gu_of_dong)
        weighted_layers = layers.unsqueeze(0) * w.unsqueeze(-1).unsqueeze(-1)
        spatial = self.spatial_features(self.distribution_unet(torch.cat([heatmap, weighted_layers], dim=1)))
        gu_feature = spatial.unsqueeze(1) + self.gu_embeddings[self.gu_of_dong].unsqueeze(0)       # [B, N, hidden]
        dong_feature = self.dong_embeddings.unsqueeze(0).expand(B, -1, -1)
        combined = self.distribution_head(torch.cat([gu_feature, dong_feature], dim=-1))
        similarity = (combined * dong_feature).sum(-1)
        score = self.pattern_matcher(torch.cat([w.unsqueeze(1).expand(B, N, -1),
                                                patterns.unsqueeze(0).expand(B, -1, -1)], dim=-1)).squeeze(-1)
        return allocate(similarity * (1 + 0.3 * score), gu, self.groups)


def allocate(scores, gu, groups):
    """Softmax of the scores within each district, multiplied by the district value."""
    out = torch.zeros_like(scores)
    for g, members in enumerate(groups):
        out[:, members] = gu[:, g].unsqueeze(-1) * F.softmax(scores[:, members], dim=-1)
    return out


def rescale_to_districts(dong, gu, groups):
    """Final correction of rounding errors, so that the sub-districts add up to the district value."""
    out = dong.clone()
    for b in range(len(out)):
        for g, members in enumerate(groups):
            total = out[b, members].sum()
            if total > 1e-8:
                out[b, members] *= gu[b, g] / total
    return out


# ---------------------------------------------------------------------------------------------------- meta-learner
class MetaLearner(nn.Module):
    """First-order MAML shared by UUDM and the Meta-Learning baseline.

    For each task, the channel weight network is adapted with T gradient steps on the support loss, which uses only
    the district values. The adapted channel weights enter the query network without interruption of the gradient.
    Subclasses set support_features, support_head, query_network and ADAPTED (the parameters of the channel weight
    network inside support_head)."""

    ADAPTED = ()

    def __init__(self, data):
        super().__init__()
        self.log_inner_lr = nn.Parameter(torch.tensor(math.log(1.0)))
        self.groups = data.groups
        self.register_buffer("seoul_mask", torch.tensor(data.grid.seoul))
        self.register_buffer("layers", data.layers, persistent=False)
        self.register_buffer("patterns", data.patterns, persistent=False)

    def weight_path_parameters(self):
        """Parameters that produce the channel weights; they are trained with a lower learning rate."""
        head = [p for name, p in self.support_head.named_parameters() if name.startswith(self.ADAPTED)]
        return list(self.support_features.parameters()) + head

    def adapt(self, H, share):
        """Inner loop of one task (Equations 5-8). Returns the adapted channel weights [1, 91]."""
        parameters = dict(self.support_head.named_parameters())
        fast = {n: p for n, p in parameters.items() if n.startswith(self.ADAPTED)}
        fixed = {n: p for n, p in parameters.items() if n not in fast}
        fixed_detached = {n: p.detach() for n, p in fixed.items()}
        alpha = self.log_inner_lr.exp()
        for _ in range(INNER_STEPS):
            with torch.enable_grad():
                leaves = {n: p.detach().requires_grad_(True) for n, p in fast.items()}
                _, scores = functional_call(self.support_head, {**fixed_detached, **leaves}, (H.detach(),))
                gradients = torch.autograd.grad(support_loss(scores, share).sum(), list(leaves.values()))
            fast = {n: p - alpha * g for (n, p), g in zip(fast.items(), gradients)}
        w, _ = functional_call(self.support_head, {**fixed, **fast}, (H,))
        return w

    def forward(self, gu, heatmap):
        """gu [B, 25], heatmap [B, 1, 64, 64] -> estimates [B, 422], channel weights [B, 91], support loss [B]."""
        share = gu / gu.sum(-1, keepdim=True).clamp_min(1e-12)
        H = self.support_features(self.layers * self.seoul_mask)         # the same for all tasks, computed once
        _, scores = self.support_head(H)
        loss_before = support_loss(scores.expand(len(gu), -1), share)    # support loss before the adaptation
        w = torch.cat([self.adapt(H, share[b:b + 1]) for b in range(len(gu))])
        dong = self.query(gu, heatmap, w)
        return rescale_to_districts(dong, gu, self.groups), w, loss_before

    def query(self, gu, heatmap, w):
        return self.query_network(heatmap, gu, w, self.layers, self.patterns)


class UUDM(MetaLearner):
    ADAPTED = ("importance_net.",)

    def __init__(self, data):
        super().__init__(data)
        self.support_features = SupportFeatures()
        self.support_head = SupportHead(len(data.layers), data.n_gu)
        self.query_network = QueryNetwork(data)


# ----------------------------------------------------------------------------------------------------------- training
def query_loss(estimates, observed):
    """Equation A.2, averaged over the tasks."""
    return ((estimates - observed) ** 2 / (observed ** 2 + 100)).mean()


class MetaTrainer:
    """UUDM and the Meta-Learning baseline."""

    MODEL = UUDM

    def __init__(self, data, train_tasks, seed, device, settings):
        self.data, self.device, self.settings = data, device, settings
        self.train_tasks, self.seed = np.array(train_tasks), seed
        set_seed(seed)
        self.model = self.MODEL(data).to(device)
        weight_path = self.model.weight_path_parameters()
        ids = {id(p) for p in weight_path}
        self.optimizer = torch.optim.Adam(
            [{"params": [p for p in self.model.parameters() if id(p) not in ids], "lr": LEARNING_RATE},
             {"params": weight_path, "lr": WEIGHT_PATH_LEARNING_RATE}], weight_decay=WEIGHT_DECAY)

    def run_epoch(self, epoch):
        self.model.train()
        order = torch.randperm(len(self.train_tasks), generator=torch.Generator().manual_seed(self.seed + epoch)).numpy()
        batches = [self.train_tasks[order[i:i + MICRO_BATCH]] for i in range(0, len(order), MICRO_BATCH)]
        for i in range(0, len(batches), self.settings.accumulate):
            self.update(batches[i:i + self.settings.accumulate])

    def update(self, micro_batches):
        self.optimizer.zero_grad(set_to_none=True)
        for tasks in micro_batches:
            gu, heatmap, dong = (x[tasks].to(self.device) for x in (self.data.gu, self.data.heatmap, self.data.dong))
            estimates, _, support = self.model(gu, heatmap)
            loss = query_loss(estimates, dong) + SUPPORT_LOSS_WEIGHT * support.mean()          # Equation A.3
            if not torch.isfinite(loss):
                raise FloatingPointError("the training loss is not finite")
            (loss / len(micro_batches)).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_NORM)
        self.optimizer.step()

    def validation_loss(self, estimates, observed):
        """Mean over the tasks of the query loss (it controls the learning rate in RQ1)."""
        return float(((estimates - observed) ** 2 / (observed ** 2 + 100)).mean(-1).mean())


if __name__ == "__main__":
    run({"uudm": MetaTrainer}, __doc__)
