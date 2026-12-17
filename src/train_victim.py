"""Train a forecasting model on a (possibly poisoned) dataset."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .utils import mae, rmse


def train_model(model, train_set, val_set, cfg, device, quiet=False):
    loader = DataLoader(train_set, batch_size=cfg.train.batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    for ep in range(cfg.train.epochs):
        model.train()
        for x, y, y_clean, _ in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.smooth_l1_loss(model(x), y)     # clean-label: y is the true future
            loss.backward()
            opt.step()
        if not quiet:
            cm, cr = evaluate_clean(model, val_set, cfg, device)
            print(f"  epoch {ep:02d} | val clean MAE {cm:.3f} RMSE {cr:.3f}")
    return model


@torch.no_grad()
def evaluate_clean(model, dataset, cfg, device):
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False)
    model.eval()
    ps, ts = [], []
    for x, y, y_clean, _ in loader:
        ps.append(model(x.to(device)).cpu())
        ts.append(y_clean.cpu())
    p, t = torch.cat(ps), torch.cat(ts)
    return mae(p, t), rmse(p, t)
