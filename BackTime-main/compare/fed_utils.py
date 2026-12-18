"""Shared FEDformer plumbing for the unified 4-method comparison.

Everything in the comparison trains the SAME victim (FEDformer) on the SAME
data split with the SAME normalization and reports the SAME metrics; only the
*attack* (how the training set is poisoned + what trigger is injected at test)
changes between methods. This file holds the parts that must be identical:

  * build_fed_config / new_fedformer : one FEDformer spec for every method
  * train_victim / eval_clean        : BackTime-style training/eval, but with
                                       the x_mark bug fixed (see note below)
  * FedWrap                          : FEDformer as a (B,N,T)->(B,N,lo)
                                       normalized callable, for gradient matching
  * AttackEvalSet / eval_attack      : ONE attacked-test definition and ONE
                                       target T(y) shared by all four methods,
                                       so MAE_A is comparable

NOTE (BackTime bug we fix): BackTime's trainer builds
    x_mark = zeros(B, encoder_inputs.shape[-1], 4)
after permuting the input to (B, T, N), so shape[-1] is N, not the sequence
length. FEDformer's DataEmbedding then adds a (B,N,d) temporal term to a
(B,T,d) value term and crashes whenever N != T (i.e. always, on PEMS). The
correct marker is (B, T, 4); we use that everywhere.
"""
import os
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from forecast_models import FEDformer
from dataset import TimeDataset

_HERE = os.path.dirname(__file__)
_DEFAULT_CFG = os.path.join(_HERE, "..", "configs", "default_config.yaml")


# --------------------------------------------------------------------------- #
# FEDformer construction (identical for surrogate and every victim)
# --------------------------------------------------------------------------- #
def build_fed_config(N, seq_len=12, pred_len=12):
    base = yaml.safe_load(open(_DEFAULT_CFG))
    m = dict(base["Model"]["FEDformer"])
    m["c_out"] = m["enc_in"] = m["dec_in"] = N
    m["seq_len"] = seq_len
    m["label_len"] = seq_len
    m["pred_len"] = pred_len
    return edict(m)


def new_fedformer(N, device, seq_len=12, pred_len=12):
    return FEDformer(build_fed_config(N, seq_len, pred_len)).to(device)


def _fed_forward(net, enc_BTN, pred_len):
    """Call FEDformer with the CORRECT marker shape (B, T, 4)."""
    B, T, N = enc_BTN.shape
    x_mark = torch.zeros(B, T, 4, device=enc_BTN.device)
    x_dec = torch.zeros(B, pred_len, N, device=enc_BTN.device)
    return net(enc_BTN, x_mark, x_dec, None)          # (B, pred_len, N)


class FedWrap(nn.Module):
    """FEDformer as a paperA-style callable: (B,N,T) normalized -> (B,N,lo).

    Returns the raw (still-normalized) network output so gradient matching can
    backprop through a clean interface, exactly like paperA's STGNN victim.
    """

    def __init__(self, net, pred_len):
        super().__init__()
        self.net = net
        self.pred_len = pred_len

    def forward(self, x):                              # x: (B, N, T) normalized
        enc = x.transpose(1, 2)                        # (B, T, N)
        out = _fed_forward(self.net, enc, self.pred_len)
        return out.transpose(1, 2)                     # (B, N, pred_len)


# --------------------------------------------------------------------------- #
# Training / clean evaluation  (BackTime semantics: raw-unit smooth_l1 / MAE)
# --------------------------------------------------------------------------- #
def _enc_from_batch(data, device):
    # data: (B, N, 1, hist) normalized  ->  (B, hist, N)
    return data.squeeze(2).permute(0, 2, 1).to(device)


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
            out = _fed_forward(net, enc, pred_len)
            out = train_set.denormalize(out)
            loss = F.smooth_l1_loss(out, labels)
            loss.backward()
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
        diff = (out - labels)
        ae += diff.abs().sum().item()
        se += (diff ** 2).sum().item()
        n += diff.numel()
    return ae / n, (se / n) ** 0.5


# --------------------------------------------------------------------------- #
# ONE attacked-test definition shared by all methods  (comparable MAE_A)
# --------------------------------------------------------------------------- #
class AttackEvalSet(TimeDataset):
    """Clean test windows + a pluggable trigger injector + the SHARED target.

    inject_fn(data_bef_raw) -> trigger_raw, where
        data_bef_raw : (B, |S|, bef_tgr_len)   history before the trigger slot
        trigger_raw  : (B, |S|, trigger_len)   raw-unit trigger to write in
    inject_fn=None means "no trigger" (clean inputs), used for the Clean row.

    The target over (S, :pattern_len) is BackTime's definition, identical for
    every method:  target = target_pattern + x[last point before the trigger].
    """

    def __init__(self, atk_vars, target_pattern, trigger_len, pattern_len,
                 bef_tgr_len, raw_data, mean, std, device,
                 num_for_hist=12, num_for_futr=12):
        super().__init__(raw_data, mean, std, device, num_for_hist, num_for_futr)
        self.atk_vars = atk_vars
        self.target_pattern = target_pattern          # (pattern_len,) raw units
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
            trig = self.inject_fn(data_bef)                    # (B,|S|,trigger_len)
            trig = trig.reshape(-1, S.shape[0], 1, self.trigger_len)
            features[:, S, :, -self.trigger_len:] = trig

        target = clean_target.clone().detach().to(self.device)
        anchor = features[:, S, :, -self.trigger_len - 1]      # (B,|S|,1)
        target[:, S, :self.pattern_len] = self.target_pattern + anchor

        features = self.normalize(features)
        return features, target, clean_target, idx


@torch.no_grad()
def eval_attack(net, atk_set, device, batch_size):
    """MAE/RMSE between triggered output and the shared target over (S, span)."""
    loader = DataLoader(atk_set, batch_size=batch_size, shuffle=False,
                        collate_fn=atk_set.collate_fn)
    pred_len = atk_set.num_for_futr
    S = atk_set.atk_vars
    p = atk_set.pattern_len
    net.eval()
    se = ae = n = 0.0
    for features, target, clean_target, idx in loader:
        enc = _enc_from_batch(features, device)
        out = atk_set.denormalize(_fed_forward(net, enc, pred_len))   # (B,futr,N)
        out = out[:, :p, S]
        tgt = target[:, S, :p].permute(0, 2, 1)                        # (B,p,|S|)
        diff = out - tgt
        ae += diff.abs().sum().item()
        se += (diff ** 2).sum().item()
        n += diff.numel()
    return ae / n, (se / n) ** 0.5
