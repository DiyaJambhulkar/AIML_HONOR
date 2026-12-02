"""PyTorch multi-modal fusion network (Unit V). Torch is imported lazily by users."""
import numpy as np
import torch
from torch import nn


class TabularBranch(nn.Module):
    """Embedding for the neighbourhood + MLP for numeric features."""

    def __init__(self, n_hoods, n_num, emb_dim=4, out_dim=32):
        super().__init__()
        self.emb = nn.Embedding(n_hoods, emb_dim)
        self.mlp = nn.Sequential(nn.Linear(emb_dim + n_num, 64), nn.ReLU(),
                                 nn.Linear(64, out_dim), nn.ReLU())

    def forward(self, xcat, xnum):
        return self.mlp(torch.cat([self.emb(xcat), xnum], dim=1))


class ImageBranch(nn.Module):
    """Tiny CNN for 3x32x32 property photos."""

    def __init__(self, out_dim=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(16, out_dim), nn.ReLU())

    def forward(self, img):
        return self.fc(self.conv(img))


class FusionNet(nn.Module):
    """Concatenates tabular + image embeddings and regresses log-price."""

    def __init__(self, n_hoods, n_num, use_image=True):
        super().__init__()
        self.use_image = use_image
        self.tab = TabularBranch(n_hoods, n_num)
        self.img = ImageBranch() if use_image else None
        in_dim = 32 + (32 if use_image else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, xcat, xnum, img):
        z = self.tab(xcat, xnum)
        if self.use_image:
            z = torch.cat([z, self.img(img)], dim=1)
        return self.head(z).squeeze(1)


def train_model(model, train_data, val_data, epochs=40, lr=3e-3, batch_size=64, seed=0):
    """Plain PyTorch training loop. *_data = (xcat, xnum, img, y) tensors.

    Returns (history list of dicts).  val RMSE is on the (standardised) target.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = train_data[0].shape[0]
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = model(train_data[0][idx], train_data[1][idx], train_data[2][idx])
            loss = loss_fn(pred, train_data[3][idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vp = model(val_data[0], val_data[1], val_data[2])
            vrmse = float(torch.sqrt(loss_fn(vp, val_data[3])))
        history.append({"epoch": ep, "train_mse": total / n, "val_rmse": vrmse})
    return history
