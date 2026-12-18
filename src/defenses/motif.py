"""Motif / matrix-profile detector (ablation 1: functional vs fixed pattern).

A FIXED target/trigger shape injected repeatedly leaves a low-distance repeated
subsequence -- a motif -- that a matrix-profile defender flags. A functional,
input-conditioned operator (and clean-label poison) leaves no constant shape, so
the same detector cannot separate poison from clean (AUC ~ 0.5). That contrast
is exactly what ablation 1 is meant to show.

Interface mirrors `spectral_signature_scores`: score every training window and
return AUC / F1 against the known poison mask. The per-window feature is the
victim's output representation (same hook as the spectral-signature detector).
The anomaly score is the NEGATIVE matrix-profile distance (self-join, z-norm
Euclidean, self excluded): windows that repeat a shared injected shape sit close
to one another, so their matrix-profile distance is small and their score high.

Caveat: this reads the effect in the victim's outputs. A fixed, repeated target
is most visible in the dirty-label setting; under clean labels the target is not
written into the data, so a near-0.5 AUC here is the expected (evaded) outcome
and is itself the point of the functional-operator contribution.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, f1_score


def _features(model, x):
    with torch.no_grad():
        return model(x).reshape(x.shape[0], -1)


def _znorm(F, eps=1e-8):
    mu = F.mean(axis=1, keepdims=True)
    sd = F.std(axis=1, keepdims=True) + eps
    return (F - mu) / sd


def motif_scores(model, dataset, poison_idx, cfg, device, max_windows=2000):
    """Matrix-profile anomaly AUC/F1 of training windows vs the poison mask."""
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False)
    feats, idxs = [], []
    model.eval()
    for x, y, y_clean, idx in loader:
        feats.append(_features(model, x.to(device)).cpu())
        idxs.append(idx)
    F = torch.cat(feats).numpy()
    idxs = torch.cat(idxs).numpy()

    poison_set = set(int(i) for i in poison_idx)
    # the O(n^2) self-join is capped; keep every poison window, subsample the rest
    if F.shape[0] > max_windows:
        is_p = np.array([int(i) in poison_set for i in idxs])
        keep = np.where(is_p)[0]
        rng = np.random.default_rng(0)
        pool = np.where(~is_p)[0]
        take = min(pool.size, max(0, max_windows - keep.size))
        rest = rng.choice(pool, size=take, replace=False)
        sel = np.sort(np.concatenate([keep, rest]))
        F, idxs = F[sel], idxs[sel]

    Z = _znorm(F)
    D = cdist(Z, Z, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    mp = D.min(axis=1)                 # matrix-profile distance per window
    scores = -mp                       # low distance (repeated motif) -> high score

    labels = np.array([1 if int(i) in poison_set else 0 for i in idxs])
    out = {"auc": float("nan"), "f1": float("nan")}
    if 0 < labels.sum() < len(labels):
        try:
            out["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            pass
        thr = np.quantile(scores, 1 - labels.mean())
        pred = (scores >= thr).astype(int)
        out["f1"] = float(f1_score(labels, pred, zero_division=0))
    return out
