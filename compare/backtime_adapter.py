"""Adapter bridging the (repo-root) comparison harness to the BackTime code.

The comparison lives in the main repo now (compare/), but the `backtime`
baseline still needs BackTime's own implementation: its TgrGCN trigger
generator, its Attacker bi-level loop, its TimeDataset and data loader, and the
FEDformer victim. Rather than copy or vendor that code, this single file is the
ONLY place that reaches into BackTime-main/. Everything else in compare/ imports
from here, so the rest of the harness has no direct BackTime dependency.

Two jobs:

1. Path + re-export. Put BackTime-main/ (and the repo root, for src/) on
   sys.path and re-export TimeDataset, load_raw_data, fft_compress, the Attacker
   base class, and a lazy FEDformer accessor (lazy because FEDformer pulls in
   matplotlib, which a graph-only run should not require).

2. OperatorAttacker. The shared attack target in this comparison is the
   FUNCTIONAL operator T_psi = scale (y_hat ~= 1.3 * y over the pattern span),
   NOT BackTime's fixed additive pattern. BackTime's Attacker hard-codes
   `target_pattern + anchor` in both the trigger-generator update and the final
   injection. OperatorAttacker overrides those so BackTime chases the SAME
   operator target every other method aims at -- keeping its trigger generator
   and bi-level optimisation intact. This is what makes MAE_A comparable.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)                       # repo root (has src/, results/)
_BACKTIME = os.path.join(_REPO, "BackTime-main")     # BackTime's own code + data

for _p in (_BACKTIME, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# BackTime pieces that do NOT need matplotlib -> safe to import eagerly.
from dataset import TimeDataset, load_raw_data          # noqa: E402
from attack import Attacker, fft_compress               # noqa: E402

DEFAULT_CFG = os.path.join(_BACKTIME, "configs", "default_config.yaml")


def data_path(dataset):
    """Absolute path to BackTime's bundled npz, independent of the cwd."""
    return os.path.join(_BACKTIME, "data", dataset, f"{dataset}.npz")


def load_fedformer_cls():
    """Import FEDformer lazily (it pulls matplotlib via AutoCorrelation)."""
    from forecast_models import FEDformer
    return FEDformer


# --------------------------------------------------------------------------- #
# Shared functional target: operator "scale"  (T_psi(y) = scale * y)
# --------------------------------------------------------------------------- #
# In normalized space the operator is simply scale * y_norm. The sequence we
# poison is in RAW units, so the raw-space equivalent of scaling the normalized
# future is:   scale * y_raw + (1 - scale) * mean   (derived from y_norm =
# (y_raw - mean)/std).  Both forms below are used across the harness.
def operator_scale_norm(y_norm, scale):
    return scale * y_norm


def operator_scale_raw(y_raw, mean, scale):
    return scale * y_raw + (1.0 - scale) * mean


# --------------------------------------------------------------------------- #
# OperatorAttacker: BackTime's Attacker aimed at the functional operator target
# --------------------------------------------------------------------------- #
class OperatorAttacker(Attacker):
    """BackTime Attacker whose target is the operator T_psi instead of a fixed
    additive pattern. Only the two places that write the post-trigger target are
    overridden; the trigger generator, timestamp selection and optimiser are
    inherited unchanged."""

    def __init__(self, *args, scale=1.3, **kw):
        super().__init__(*args, **kw)
        self.scale = float(scale)

    def _op_target(self, clean_seg_raw):
        """Operator-scale target in RAW units for a clean future segment."""
        return operator_scale_raw(clean_seg_raw, self.dataset.mean, self.scale)

    # read slices from CLEAN data so the pattern region holds the un-poisoned
    # future y that the operator scales (BackTime read poisoned_data, which is
    # fine for a fixed pattern but would double-scale a functional one).
    def get_trigger_slices(self, bef_len, aft_len):
        assert not self.dataset.use_timestamp, \
            "OperatorAttacker supports PEMS-style (no-timestamp) data only"
        slices = []
        T = self.dataset.data.shape[-1]
        for idx in self.atk_ts.tolist():
            if idx + aft_len < T and idx - bef_len >= 0:
                slices.append(self.dataset.data[..., idx - bef_len:idx + aft_len].detach().clone())
        return slices

    def sparse_inject(self):
        import torch
        assert hasattr(self, "atk_vars") and hasattr(self, "atk_ts")
        self.dataset.init_poison_data()
        S = self.atk_vars
        tgr = self.trigger_generator.output_dim
        ptn = self.pattern_len
        for beg in self.atk_ts.tolist():
            data_bef = self.dataset.data[S, 0:1, beg - self.trigger_generator.input_dim:beg]
            data_bef = self.dataset.normalize(data_bef).reshape(-1, self.trigger_generator.input_dim)
            triggers = self.trigger_generator(data_bef)[0]
            triggers = self.dataset.denormalize(triggers).reshape(len(S), 1, -1)
            self.dataset.poisoned_data[S, 0:1, beg:beg + tgr] = triggers.detach()
            ps = beg + tgr
            clean_seg = self.dataset.data[S, 0:1, ps:ps + ptn].clone()     # raw clean future
            self.dataset.poisoned_data[S, 0:1, ps:ps + ptn] = self._op_target(clean_seg)

    def update_trigger_generator(self, net, epoch, epochs, use_timestamps=False):
        import tqdm
        import torch
        import torch.nn.functional as F
        assert not use_timestamps, "OperatorAttacker: timestamps not supported"
        S = self.atk_vars
        fi, tgr, ptn, fo = (self.fct_input_len, self.trigger_len,
                            self.pattern_len, self.fct_output_len)
        tgr_slices = self.get_trigger_slices(fi - tgr, tgr + ptn + fo)
        for sl in tqdm.tqdm(tgr_slices, desc=f"Attacking(op) {epoch}/{epochs}"):
            sl = sl.to(self.device)[:, 0:1, :]
            data_bef = sl[S, :, fi - tgr - self.bef_tgr_len:fi - tgr].reshape(-1, self.bef_tgr_len)
            triggers, perturbations = self.predict_trigger(data_bef)
            triggers = triggers.reshape(S.shape[0], -1, tgr)
            sl[S, :, fi - tgr:fi] = triggers
            clean_seg = sl[S, :, fi:fi + ptn].clone()                      # raw clean future
            sl[S, :, fi:fi + ptn] = self._op_target(clean_seg)             # operator target

            batch_inputs = torch.stack([sl[..., i:i + fi] for i in range(ptn)], dim=0)
            batch_labels = torch.stack([sl[..., i + fi:i + fi + fo].detach() for i in range(ptn)], dim=0)
            batch_inputs = self.dataset.normalize(batch_inputs[:, :, 0:1, :])
            batch_labels = batch_labels[:, :, 0, :]
            loss_decay = (ptn - torch.arange(0, ptn, dtype=torch.float32, device=self.device)) / ptn

            self.attack_optim.zero_grad()
            batch_inputs = batch_inputs.squeeze(2).permute(0, 2, 1)
            batch_labels = batch_labels.permute(0, 2, 1)
            x_mark = torch.zeros(batch_inputs.shape[0], batch_inputs.shape[1], 4, device=self.device)
            x_des = torch.zeros_like(batch_labels)
            out = self.dataset.denormalize(net(batch_inputs, x_mark, x_des, None))
            loss_bkd = F.mse_loss(out[:, :, S], batch_labels[:, :, S], reduction="none").mean(dim=(1, 2))
            loss_bkd = torch.sum(loss_bkd * loss_decay)
            loss_norm = torch.abs(torch.sum(perturbations, dim=1)).mean()
            (loss_bkd + self.lam_norm * loss_norm).backward()
            self.attack_optim.step()
        self.atk_scheduler.step()
