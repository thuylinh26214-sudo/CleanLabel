"""Evaluation: the metrics the paper reports.

- Clean task: MAE / RMSE on clean inputs (natural forecasting intact).
- Attack success: fidelity of the triggered output to T_psi(y_clean), i.e. how
  well the backdoor reproduces the OPERATOR applied to each input's own future
  (not a template match to a fixed shape; that is the point of contribution 2).
- Cross-talk matrix C (contribution c): firing variable i's trigger, how much
  does variable j's forecast move. Near-diagonal C == independent control.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .utils import mae, rmse


@torch.no_grad()
def attack_success(model, attack, test_set, cfg, device):
    """MAE/RMSE between triggered output and T_psi(y) over target vars+span."""
    loader = DataLoader(test_set, batch_size=cfg.train.batch_size, shuffle=False)
    model.eval()
    S = attack.atk_vars
    p = attack.pattern_len
    preds, tgts = [], []
    for x, y, y_clean, _ in loader:
        x, y_clean = x.to(device), y_clean.to(device)
        x_trig = attack.trigger_apply(x)
        out = model(x_trig)[:, S, :p]
        seg = y_clean[:, S, :p].transpose(1, 2)
        tgt = attack.operator(seg).transpose(1, 2)
        preds.append(out.cpu()); tgts.append(tgt.cpu())
    P, T = torch.cat(preds), torch.cat(tgts)
    return mae(P, T), rmse(P, T)


@torch.no_grad()
def crosstalk_matrix(model, attack, test_set, cfg, device, max_batches=4):
    """C[i,j]: mean |change in var j's forecast| when only var i's trigger fires.

    Computed on the target variables S. Returns (S, S) tensor normalized so the
    largest entry is 1; a near-diagonal matrix supports contribution c.
    """
    loader = DataLoader(test_set, batch_size=cfg.train.batch_size, shuffle=False)
    model.eval()
    S = attack.atk_vars
    nS = S.numel()
    C = torch.zeros(nS, nS)
    count = 0
    for bi, (x, y, y_clean, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x = x.to(device)
        base = model(x)
        for ii in range(nS):
            x_one = x.clone()
            trig = attack.make_trigger(x)                 # (B, S, tgr)
            # keep only variable ii's trigger
            mask = torch.zeros_like(trig); mask[:, ii] = 1.0
            x_one[:, S, -attack.trigger_len:] += trig * mask
            out = model(x_one)
            delta = (out[:, S, :] - base[:, S, :]).abs().mean(dim=(0, 2))  # (S,)
            C[ii] += delta.cpu()
        count += 1
    C = C / max(count, 1)
    C = C / (C.max() + 1e-12)
    return C


def crosstalk_summary(C):
    """Diagonal dominance: mean diagonal / mean off-diagonal (higher is better)."""
    d = torch.diag(C).mean().item()
    off = (C.sum() - torch.diag(C).sum()) / (C.numel() - C.shape[0] + 1e-8)
    return {"diag_mean": d, "offdiag_mean": float(off),
            "dominance": float(d / (off + 1e-8))}
