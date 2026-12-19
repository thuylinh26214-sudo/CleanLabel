"""Shared victim plumbing for the unified 4-method comparison.

Every method trains the SAME victim architecture on the SAME split with the SAME
normalization and reports the SAME metrics; only the *attack* differs. This file
holds the parts that must be identical:

  * new_victim / build_fed_config : one victim spec (FEDformer or STGCN) for all
  * train_victim / eval_clean     : BackTime-style training/eval, with the
                                    x_mark shape bug fixed (see note below)
  * FedWrap                       : victim as a (B,N,T)->(B,N,lo) normalized
                                    callable, for gradient matching
  * AttackEvalSet / eval_attack   : ONE attacked-test definition and ONE shared
                                    target T_psi(y) = scale * y, so MAE_A is
                                    comparable across methods

NOTE (BackTime bug we fix): BackTime builds x_mark = zeros(B, enc.shape[-1], 4)
after permuting to (B,T,N), so shape[-1] is N not the sequence length, and
FEDformer's embedding crashes when N != T. The correct marker is (B, T, 4).
"""
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from compare.backtime_adapter import (TimeDataset, load_fedformer_cls, DEFAULT_CFG,
                                      operator_scale_raw)


# --------------------------------------------------------------------------- #
# Victim construction (identical for surrogate and every victim)
# --------------------------------------------------------------------------- #
def build_fed_config(N, seq_len=12, pred_len=12):
    base = yaml.safe_load(open(DEFAULT_CFG))
    m = dict(base["Model"]["FEDformer"])
    m["c_out"] = m["enc_in"] = m["dec_in"] = N
    m["seq_len"] = seq_len
    m["label_len"] = seq_len
    m["pred_len"] = pred_len
    return edict(m)


def new_fedformer(N, device, seq_len=12, pred_len=12):
    FEDformer = load_fedformer_cls()
    return FEDformer(build_fed_config(N, seq_len, pred_len)).to(device)


def _fed_forward(net, enc_BTN, pred_len):
    """Call the victim with the CORRECT marker shape (B, T, 4)."""
    B, T, N = enc_BTN.shape
    x_mark = torch.zeros(B, T, 4, device=enc_BTN.device)
    x_dec = torch.zeros(B, pred_len, N, device=enc_BTN.device)
    return net(enc_BTN, x_mark, x_dec, None)          # (B, pred_len, N)


class FedWrap(nn.Module):
    """Victim as a paperA-style callable: (B,N,T) normalized -> (B,N,lo)."""

    def __init__(self, net, pred_len):
        super().__init__()
        self.net = net
        self.pred_len = pred_len

    def forward(self, x):                              # x: (B, N, T) normalized
        out = _fed_forward(self.net, x.transpose(1, 2), self.pred_len)
        return out.transpose(1, 2)                     # (B, N, pred_len)


# --------------------------------------------------------------------------- #
# STGCN victim behind FEDformer's exact (enc, x_mark, x_dec, mask) interface
# --------------------------------------------------------------------------- #
class STGCNFedAPI(nn.Module):
    def __init__(self, stgcn):
        super().__init__()
        self.stgcn = stgcn
        self.readout = stgcn.readout

    def forward(self, enc, x_mark=None, x_dec=None, mask=None):
        return self.stgcn(enc.transpose(1, 2)).transpose(1, 2)    # (B,pred_len,N)


def new_stgcn(N, device, A, seq_len=12, pred_len=12, hidden=32):
    from src.victims.stgcn import STGCN
    if not torch.is_tensor(A):
        A = torch.tensor(np.asarray(A), dtype=torch.float32)
    A = A.to(device).float()
    return STGCNFedAPI(STGCN(N, seq_len, pred_len, A, hidden=hidden)).to(device)


def new_victim(arch, N, device, A=None, seq_len=12, pred_len=12):
    if arch == "stgcn":
        if A is None:
            raise ValueError("STGCN victim needs an adjacency A (pass ctx['A'])")
        return new_stgcn(N, device, A, seq_len, pred_len)
    return new_fedformer(N, device, seq_len, pred_len)


def readout_params(net):
    """Final-linear parameters: the cheap gradient-matching slice."""
    if isinstance(net, STGCNFedAPI):
        return list(net.readout.parameters())
    return list(net.decoder.projection.parameters())       # FEDformer


def gm_params(net, scope):
    """Gradient-matching slice. scope 'all' = full Witches' Brew (strong),
    'readout' = final linear only (cheap; use if 'all' OOMs on FEDformer)."""
    if scope == "all":
        return [p for p in net.parameters() if p.requires_grad]
    return readout_params(net)


# --------------------------------------------------------------------------- #
# Training / clean evaluation  (BackTime semantics: raw-unit smooth_l1 / MAE)
# --------------------------------------------------------------------------- #
def _enc_from_batch(data, device):
    return data.squeeze(2).permute(0, 2, 1).to(device)       # (B,N,1,hist)->(B,hist,N)


def train_victim(net, train_set, device, epochs, lr, batch_size, quiet=True):
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    pred_len = train_set.num_for_futr
    for ep in range(epochs):
        net.train()
        for data, ptgt, ctgt, idx in loader:
            enc = _enc_from_batch(data, device)
            labels = ptgt.permute(0, 2, 1).to(device)        # (B, futr, N) raw
            opt.zero_grad()
            out = train_set.denormalize(_fed_forward(net, enc, pred_len))
            F.smooth_l1_loss(out, labels).backward()
            opt.step()
        if not quiet:
            cm, cr = eval_clean(net, train_set, device, batch_size)
            print(f"    epoch {ep:02d} | train-set clean MAE {cm:.3f}")
    return net


@torch.no_grad()
def eval_clean(net, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    pred_len = dataset.num_for_futr
    net.eval()
    se = ae = n = 0.0
    for data, ptgt, ctgt, idx in loader:
        enc = _enc_from_batch(data, device)
        labels = ctgt.permute(0, 2, 1).to(device)            # clean future, raw
        out = dataset.denormalize(_fed_forward(net, enc, pred_len))
        diff = out - labels
        ae += diff.abs().sum().item(); se += (diff ** 2).sum().item(); n += diff.numel()
    return ae / n, (se / n) ** 0.5


# --------------------------------------------------------------------------- #
# ONE attacked-test definition shared by all methods  (comparable MAE_A)
# --------------------------------------------------------------------------- #
class AttackEvalSet(TimeDataset):
    """Clean test windows + a pluggable trigger injector + the SHARED operator
    target.  inject_fn(data_bef_raw)->trigger_raw; None means no trigger (clean).

    Shared target over (S, :pattern_len):  T_psi(y) = scale * y_clean  (operator
    'scale'), the SAME target every method aims at, so MAE_A is comparable.
    """

    def __init__(self, atk_vars, scale, trigger_len, pattern_len, bef_tgr_len,
                 raw_data, mean, std, device, num_for_hist=12, num_for_futr=12):
        super().__init__(raw_data, mean, std, device, num_for_hist, num_for_futr)
        self.atk_vars = atk_vars
        self.scale = float(scale)
        self.trigger_len = trigger_len
        self.pattern_len = pattern_len
        self.bef_tgr_len = bef_tgr_len
        self.inject_fn = None

    def collate_fn(self, data):
        features, ptgt, clean_target, idx = zip(*data)
        features = torch.stack(features, dim=0)                 # (B,N,1,hist) norm
        clean_target = torch.stack(clean_target, dim=0)        # (B,N,futr) raw
        features = self.denormalize(features)                  # raw

        S = self.atk_vars
        if self.inject_fn is not None:
            data_bef = features[:, S, 0,
                                -self.trigger_len - self.bef_tgr_len:-self.trigger_len]
            trig = self.inject_fn(data_bef).reshape(-1, S.shape[0], 1, self.trigger_len)
            features[:, S, :, -self.trigger_len:] = trig

        target = clean_target.clone().detach().to(self.device)
        p = self.pattern_len
        target[:, S, :p] = operator_scale_raw(clean_target[:, S, :p].to(self.device),
                                              self.mean, self.scale)
        features = self.normalize(features)
        return features, target, clean_target, idx


@torch.no_grad()
def eval_attack(net, atk_set, device, batch_size):
    """MAE/RMSE between triggered output and the shared operator target."""
    loader = DataLoader(atk_set, batch_size=batch_size, shuffle=False,
                        collate_fn=atk_set.collate_fn)
    pred_len = atk_set.num_for_futr
    S = atk_set.atk_vars
    p = atk_set.pattern_len
    net.eval()
    se = ae = n = 0.0
    for features, target, clean_target, idx in loader:
        enc = _enc_from_batch(features, device)
        out = atk_set.denormalize(_fed_forward(net, enc, pred_len))[:, :p, S]
        tgt = target[:, S, :p].permute(0, 2, 1)
        diff = out - tgt
        ae += diff.abs().sum().item(); se += (diff ** 2).sum().item(); n += diff.numel()
    return ae / n, (se / n) ** 0.5
