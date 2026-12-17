"""Fine-pruning defense (Liu et al., 2018).

Run clean data through the model, find the readout units that stay dormant
(low average activation), prune them, then briefly fine-tune on clean data.
A backdoor that hides in dormant units is removed; one entangled with useful
units survives. Returns the pruned-and-tuned model so attack success can be
re-measured after the defense.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def _readout_activation(model, loader, device):
    # proxy: magnitude of the readout input features averaged over clean data
    acts = None
    n = 0
    for x, y, y_clean, _ in loader:
        x = x.to(device)
        out = model(x)                       # (B, N, H)
        a = out.abs().mean(dim=(0, 1))       # per-horizon magnitude
        acts = a if acts is None else acts + a
        n += 1
    return acts / max(n, 1)


def fine_prune(model, clean_set, cfg, device, prune_frac=0.2, tune_epochs=1):
    loader = DataLoader(clean_set, batch_size=cfg.train.batch_size, shuffle=True)
    # prune the lowest-activation readout columns
    if hasattr(model, "readout") and isinstance(model.readout, torch.nn.Linear):
        acts = _readout_activation(model, loader, device)
        k = int(prune_frac * acts.numel())
        if k > 0:
            dead = torch.topk(acts, k, largest=False).indices
            with torch.no_grad():
                model.readout.weight[dead] = 0.0
                if model.readout.bias is not None:
                    model.readout.bias[dead] = 0.0
    # short clean fine-tune
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    model.train()
    for _ in range(tune_epochs):
        for x, y, y_clean, _ in loader:
            opt.zero_grad()
            loss = F.smooth_l1_loss(model(x.to(device)), y_clean.to(device))
            loss.backward()
            opt.step()
    return model
