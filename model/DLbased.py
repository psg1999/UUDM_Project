"""U-Net baseline: district heatmap and raster layers -> one score for each sub-district.

    python DLbased.py --experiment rq1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import GRADIENT_NORM, evaluate, run, set_seed

BATCH = 16
LEARNING_RATE = 1e-3


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.enc1 = _conv_block(len(data.layers) + 1, 64)
        self.enc2 = _conv_block(64, 128)
        self.enc3 = _conv_block(128, 256)
        self.enc4 = _conv_block(256, 512)
        self.bottleneck = _conv_block(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = _conv_block(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = _conv_block(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = _conv_block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = _conv_block(128, 64)
        self.out_conv = nn.Conv2d(64, 1, 1)
        self.fc1 = nn.Linear(64 * 64 + data.n_gu, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, data.n_dong)
        self.groups = data.groups
        self.register_buffer("seoul_mask", torch.tensor(data.grid.seoul))
        self.register_buffer("layers", data.layers, persistent=False)

    def forward(self, gu, heatmap):
        e1 = self.enc1(torch.cat([heatmap, self.layers.unsqueeze(0).expand(len(gu), -1, -1, -1)], dim=1))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        x = self.bottleneck(F.max_pool2d(e4, 2))
        x = self.dec4(torch.cat([self.up4(x), e4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), e3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), e2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), e1], dim=1))
        x = (self.out_conv(x) * self.seoul_mask).flatten(1)
        x = F.dropout(F.relu(self.fc1(torch.cat([x, gu], dim=1))), p=0.2, training=self.training)
        x = F.dropout(F.relu(self.fc2(x)), p=0.2, training=self.training)
        scores = self.fc3(x)
        out = torch.zeros_like(scores)
        for b in range(len(gu)):
            for g, members in enumerate(self.groups):
                out[b, members] = gu[b, g] * F.softmax(scores[b, members], dim=0)
        return out


class UNetTrainer:
    def __init__(self, data, train_tasks, seed, device, settings):
        self.data, self.device = data, device
        set_seed(seed)
        self.loader = DataLoader(train_tasks, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
        self.model = UNet(data).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)

    def run_epoch(self, epoch):
        self.model.train()
        for tasks in self.loader:
            gu, heatmap, dong = (x[tasks].to(self.device) for x in (self.data.gu, self.data.heatmap, self.data.dong))
            estimates = self.model(gu, heatmap)
            district_loss = sum(F.mse_loss(estimates[:, members].sum(1), gu[:, g])
                                for g, members in enumerate(self.data.groups))
            loss = F.mse_loss(estimates, dong) + 0.1 * district_loss
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_NORM)
            self.optimizer.step()

    def validation_loss(self, estimates, observed):
        return evaluate(estimates, observed)["mse"]


if __name__ == "__main__":
    run({"unet": UNetTrainer}, __doc__)
