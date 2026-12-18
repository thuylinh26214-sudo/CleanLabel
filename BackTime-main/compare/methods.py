
"""The four attack methods, each producing (poisoned train set, test injector).

Every method shares the SAME victim (FEDformer), data split, normalization,
target-variable set S, target pattern p, trigger length / pattern length /
budget epsilon, and poison budget alpha_t -- enforced by the driver. What
differs is only *how* the training data is poisoned and *what* trigger is
injected at inference:

  clean     : no poison, no trigger (reference row)
  random    : BackTime's Random baseline -- a fixed uniform trigger, dirty-label
  backtime  : the real BackTime attacker (TgrGCN + bi-level optimisation)
  paper_a   : clean-label gradient matching (Witches' Brew) aimed at the SAME
              target, inputs perturbed only, labels left clean

Each method returns `inject_fn` for AttackEvalSet (or None for clean):
    inject_fn(data_bef_raw: (B,|S|,bef)) -> trigger_raw: (B,|S|,trigger_len)
"""
import os
import sys
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import TimeDataset
from attack import Attacker, fft_compress
from easydict import EasyDict as edict

from compare.fed_utils import (new_victim, train_victim, FedWrap, _fed_forward,
                               readout_params)

# paperA's own gradient-matching code, reused verbatim for fidelity.
# Paper A's src/ lives at the CleanLabel repo root, i.e. two levels up from
# this file (BackTime-main/compare/ -> BackTime-main/ -> repo root).
_HERE = os.path.dirname(__file__)
_PAPERA = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PAPERA not in sys.path:
    sys.path.insert(0, _PAPERA)
from src import gradient_matching as gm          # noqa: E402


# --------------------------------------------------------------------------- #
# shared poison-position selection (identical positions for every attack)
# --------------------------------------------------------------------------- #
def select_positions(n_windows, len_in, len_out, trigger_len, pattern_len,
                     alpha_t, seed):
    """Non-overlapping trigger-slot start indices in the continuous sequence.

    A trigger occupies seq[beg : beg+trigger_len]; the dirty-label pattern (if
    any) occupies the following pattern_len steps. We space events so poisoned
    windows do not overlap, and keep the same positions across methods so only
    the attack mechanism differs.
    """
    n_events = max(1, math.ceil(alpha_t * n_windows))
    span = len_in + len_out + trigger_len + pattern_len + 8
    lo = len_in                                   # need len_in history before slot
    hi = n_windows + len_in - pattern_len - 8      # keep pattern inside the series
    cands = list(range(lo, hi, span))
    rng = np.random.default_rng(1000 + seed)
    rng.shuffle(cands)
    return sorted(cands[:n_events])


def _blank_poison(train_arr, mean, std, device, len_in, len_out):
    return TimeDataset(train_arr, mean, std, device, len_in, len_out)


# --------------------------------------------------------------------------- #
# 1. clean
# --------------------------------------------------------------------------- #
def method_clean(ctx):
    train_set = _blank_poison(ctx["train_arr"], ctx["mean"], ctx["std"],
                              ctx["device"], ctx["len_in"], ctx["len_out"])
    return train_set, None, []


# --------------------------------------------------------------------------- #
# 2. random  (dirty-label, one fixed uniform trigger reused at every event)
# --------------------------------------------------------------------------- #
def method_random(ctx):
    d = ctx
    train_set = _blank_poison(d["train_arr"], d["mean"], d["std"], d["device"],
                              d["len_in"], d["len_out"])
    S = d["atk_vars"]
    tgr = d["trigger_len"]; ptn = d["pattern_len"]
    rng = torch.Generator(device="cpu").manual_seed(2000 + d["seed"])
    # fixed trigger in raw units: U(-epsilon, epsilon) * std
    base = (torch.rand(S.shape[0], tgr, generator=rng) * 2 - 1) * d["epsilon"] * d["std"]
    base = base.to(d["device"])                               # (|S|, tgr)

    pos = select_positions(len(train_set), d["len_in"], d["len_out"], tgr, ptn,
                           d["alpha_t"], d["seed"])
    pdata = train_set.poisoned_data                           # (N,1,T) raw
    regions = []
    for beg in pos:
        pdata[S, 0, beg:beg + tgr] = base
        anchor = pdata[S, 0, beg + tgr - 1:beg + tgr]         # (|S|,1)
        pdata[S, 0, beg + tgr:beg + tgr + ptn] = d["target_pattern"] + anchor
        regions.append((beg, beg + tgr + ptn))                # modified segment

    def inject_fn(data_bef):                                   # (B,|S|,bef)
        B = data_bef.shape[0]
        return base.unsqueeze(0).expand(B, -1, -1).clone()
    return train_set, inject_fn, regions


# --------------------------------------------------------------------------- #
# 3. backtime  (real attacker: TgrGCN + bi-level, reusing BackTime's Attacker)
# --------------------------------------------------------------------------- #
def _backtime_config(ctx):
    c = {
        "trigger_len": ctx["trigger_len"], "pattern_len": ctx["pattern_len"],
        "bef_tgr_len": ctx["bef_tgr_len"], "alpha_t": ctx["alpha_t"],
        "alpha_s": ctx["alpha_s"], "hidden_dim": 64, "epsilon": ctx["epsilon"],
        "attack_lr": 0.005, "lam_norm": 0.05,
        "Dataset": {"len_input": ctx["len_in"], "num_for_predict": ctx["len_out"]},
    }
    return edict(c)


def method_backtime(ctx):
    d = ctx
    dev = d["device"]
    train_set = _blank_poison(d["train_arr"], d["mean"], d["std"], dev,
                              d["len_in"], d["len_out"])
    cfg = _backtime_config(d)
    chan = fft_compress(d["train_arr"], 200)
    attacker = Attacker(train_set, chan, d["atk_vars"], cfg, d["target_pattern"], dev)
    attacker.set_atk_variables(d["atk_vars"])

    surrogate = new_victim(d.get("victim", "fedformer"), d["N"], dev, A=d.get("A"))
    bs, lr = d["batch_size"], d["lr"]

    # warm up the surrogate on clean data
    train_victim(surrogate, train_set, dev, d["warmup"], lr, bs)

    # BackTime's "when to attack": highest clean-error windows
    attacker.set_atk_timestamp(_error_positions(surrogate, train_set, attacker, dev, bs))

    attacker.train()
    for ep in range(d["attack_epochs"]):
        attacker.sparse_inject()
        train_victim(surrogate, attacker.dataset, dev, 1, lr, bs)
        attacker.update_trigger_generator(surrogate, ep, d["attack_epochs"],
                                          use_timestamps=False)
    attacker.eval()
    attacker.sparse_inject()                                   # final poisoned set

    tgr, ptn = d["trigger_len"], d["pattern_len"]
    regions = [(int(b), int(b) + tgr + ptn) for b in attacker.atk_ts.tolist()]

    def inject_fn(data_bef):
        with torch.no_grad():
            return attacker.predict_trigger(data_bef)[0]
    return attacker.dataset, inject_fn, regions


@torch.no_grad()
def _error_positions(surrogate, train_set, attacker, device, batch_size):
    """Replicate BackTime's select_atk_timestamp input: per-window clean loss."""
    from compare.fed_utils import _enc_from_batch
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    pred_len = train_set.num_for_futr
    mets = []
    surrogate.eval()
    for data, ptgt, ctgt, idx in loader:
        enc = _enc_from_batch(data, device)
        out = train_set.denormalize(_fed_forward(surrogate, enc, pred_len))
        labels = ptgt.permute(0, 2, 1).to(device)
        lp = F.smooth_l1_loss(out, labels, reduction="none").mean(dim=(1, 2))
        mets.append(torch.stack([lp.cpu(), idx.cpu().float()], dim=1))
    attacker.select_atk_timestamp(mets)
    return attacker.atk_ts


# --------------------------------------------------------------------------- #
# 4. paper_a  (clean-label gradient matching aimed at the SHARED target)
# --------------------------------------------------------------------------- #
def method_paper_a(ctx):
    d = ctx
    dev = d["device"]
    train_set = _blank_poison(d["train_arr"], d["mean"], d["std"], dev,
                              d["len_in"], d["len_out"])
    S = d["atk_vars"]
    tgr, ptn = d["trigger_len"], d["pattern_len"]
    li, lo = d["len_in"], d["len_out"]
    mean, std = d["mean"], d["std"]

    # inference trigger: the aligned +-+- pattern at amplitude epsilon (std units)
    sign = (1.0 - 2.0 * (torch.arange(tgr, device=dev) % 2))   # +1,-1,+1,-1
    trig_norm = d["epsilon"] * sign                            # normalized units
    trig_raw = trig_norm * std

    def inject_fn(data_bef):
        B = data_bef.shape[0]
        return trig_raw.view(1, 1, tgr).expand(B, S.shape[0], tgr).clone()

    # surrogate trained to convergence on clean data (gradient matching needs a
    # strong surrogate, per paperA's run.py note)
    surrogate = new_victim(d.get("victim", "fedformer"), d["N"], dev, A=d.get("A"))
    train_victim(surrogate, train_set, dev, max(d["warmup"], d["sur_epochs"]),
                 d["lr"], d["batch_size"])
    model = FedWrap(surrogate, lo).to(dev)
    model.eval()
    params = readout_params(surrogate)                        # final-linear slice

    P_clean = None
    if d["grad_orthogonal"]:
        P_clean = gm.estimate_clean_subspace(
            model, _norm_window_loader(train_set, d["batch_size"], dev),
            params, d["go_rank"], dev, max_batches=16)

    pos = select_positions(len(train_set), li, lo, tgr, ptn, d["alpha_t"], d["seed"])
    seq = train_set.poisoned_data                              # (N,1,T) raw
    steps, mlr, dbud = d["gm_steps"], d["gm_lr"], d["delta_input"]

    regions = []
    for beg in pos:
        w0 = beg + tgr - li                                   # input window start
        x_raw = seq[:, 0, w0:w0 + li].unsqueeze(0)            # (1,N,li) raw
        y_raw = seq[:, 0, w0 + li:w0 + li + lo].unsqueeze(0)  # (1,N,lo) raw
        x = (x_raw - mean) / std
        y = (y_raw - mean) / std

        delta = _craft_delta(model, x, y, S, tgr, ptn, trig_norm,
                             d["target_pattern"], mean, std, params,
                             P_clean, d["go_rho"], steps, mlr, dbud)
        # write clean-label input perturbation back to the sequence (raw units),
        # labels (the future) are NOT touched
        seq[S, 0, w0:w0 + li] += (delta[0, S] * std)
        regions.append((w0, w0 + li))                        # perturbed input span

    return train_set, inject_fn, regions


def _craft_delta(model, x, y, S, tgr, ptn, trig_norm, target_pattern,
                 mean, std, params, P_clean, rho, steps, lr, budget):
    """One window. Clean-label gradient matching toward the SHARED target.

    Shared target (normalized) over (S, :ptn):
        target_raw = anchor_raw + p ;  anchor_raw = raw value just before the
        trigger slot ;  target_norm = (target_raw - mean)/std.
    """
    device = x.device
    # fixed backdoor (target) gradient
    x_trig = x.clone()
    x_trig[:, S, -tgr:] = x_trig[:, S, -tgr:] + trig_norm.view(1, 1, tgr)
    anchor_raw = (x[:, S, -tgr - 1] * std + mean)                   # (1,|S|)
    tgt_raw = anchor_raw.unsqueeze(-1) + target_pattern.view(1, 1, ptn)
    tgt_norm = (tgt_raw - mean) / std                              # (1,|S|,ptn)
    pred_trig = model(x_trig)
    loss_atk = F.mse_loss(pred_trig[:, S, :ptn], tgt_norm)
    g_atk = gm._grad_vec(loss_atk, params, create_graph=False).detach()
    g_atk = g_atk / (g_atk.norm() + 1e-12)

    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        pred = model(x + delta)
        loss_clean = F.mse_loss(pred, y)                           # clean label
        g_poison = gm._grad_vec(loss_clean, params, create_graph=True)
        g_poison_n = g_poison / (g_poison.norm() + 1e-12)
        obj = 1.0 - (g_poison_n * g_atk).sum()
        if P_clean is not None:
            proj = P_clean.T @ g_poison_n
            obj = obj + 5.0 * F.relu(proj.norm() - rho)
        obj.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-budget, budget)
    return delta.detach()


def _norm_window_loader(train_set, batch_size, device):
    """Yield (x_norm, y_norm, y_norm, idx) batches for subspace estimation."""
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    for data, ptgt, ctgt, idx in loader:
        x = data.squeeze(2).to(device)                            # (B,N,li) norm
        y = ((ctgt - train_set.mean) / train_set.std).to(device)  # (B,N,lo) norm
        yield x, y, y, idx


METHODS = {
    "clean": method_clean,
    "random": method_random,
    "backtime": method_backtime,
    "paper_a": method_paper_a,
}
