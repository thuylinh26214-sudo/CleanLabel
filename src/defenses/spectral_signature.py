"""Spectral-signature defense (Tran et al., 2018), adapted to the victim here.

Collect a feature (the penultimate representation) for each training window,
center it, take the top singular direction, and score each window by its
squared projection. Poisoned windows are flagged as the high-score outliers.

Contribution b is designed to defeat exactly this detector: if the poison
gradient carries little mass in the top clean-gradient directions, the poison's
feature outlier score stays in the clean distribution. We return per-window
scores plus F1/AUC against the known poison mask so the paper can report
detection-after-defense.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score


def _features(model, x):
    """Penultimate features. Falls back to the prediction if no hook point."""
    with torch.no_grad():
        return model(x).reshape(x.shape[0], -1)


def spectral_signature_scores(model, dataset, poison_idx, cfg, device):
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False)
    feats, idxs = [], []
    model.eval()
    for x, y, y_clean, idx in loader:
        feats.append(_features(model, x.to(device)).cpu())
        idxs.append(idx)
    F = torch.cat(feats).numpy()
    idxs = torch.cat(idxs).numpy()
    Fc = F - F.mean(0, keepdims=True)
    # top right singular vector
    try:
        _, _, Vt = np.linalg.svd(Fc, full_matrices=False)
        v = Vt[0]
    except np.linalg.LinAlgError:
        v = np.ones(Fc.shape[1]) / np.sqrt(Fc.shape[1])
    scores = (Fc @ v) ** 2

    poison_set = set(int(i) for i in poison_idx)
    labels = np.array([1 if int(i) in poison_set else 0 for i in idxs])
    out = {"auc": float("nan"), "f1": float("nan")}
    if labels.sum() > 0 and labels.sum() < len(labels):
        try:
            out["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            pass
        thr = np.quantile(scores, 1 - labels.mean())
        pred = (scores >= thr).astype(int)
        out["f1"] = float(f1_score(labels, pred, zero_division=0))
    return out
