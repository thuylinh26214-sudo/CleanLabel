"""Activation-clustering defense (Chen et al., 2018).

Collect a representation for each training window, reduce it, and split the
windows into two clusters. A backdoor tends to carve out its own small cluster
(the poisoned windows share an activation signature), so the distance of each
window to the LARGE (presumed-clean) cluster centre is an anomaly score.

We report per-window AUC/F1 against the known poison mask, mirroring the
spectral-signature interface, so the paper can report detection-after-defense
for this backdoor-specific detector too (not just a generic one).
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, f1_score


def _features(model, x):
    with torch.no_grad():
        return model(x).reshape(x.shape[0], -1)


def activation_clustering_scores(model, dataset, poison_idx, cfg, device,
                                 n_components=10):
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False)
    feats, idxs = [], []
    model.eval()
    for x, y, y_clean, idx in loader:
        feats.append(_features(model, x.to(device)).cpu())
        idxs.append(idx)
    F = torch.cat(feats).numpy()
    idxs = torch.cat(idxs).numpy()

    Fc = F - F.mean(0, keepdims=True)
    # PCA (top components via SVD) to keep KMeans well-conditioned
    try:
        U, S, _ = np.linalg.svd(Fc, full_matrices=False)
        k = min(n_components, U.shape[1])
        Z = U[:, :k] * S[:k]
    except np.linalg.LinAlgError:
        Z = Fc[:, :min(n_components, Fc.shape[1])]

    out = {"auc": float("nan"), "f1": float("nan")}
    if Z.shape[0] < 2:
        return out
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Z)
    lab = km.labels_
    big = 0 if (lab == 0).sum() >= (lab == 1).sum() else 1
    centre_big = Z[lab == big].mean(0)
    scores = np.linalg.norm(Z - centre_big, axis=1)       # far from clean centre = suspect

    poison_set = set(int(i) for i in poison_idx)
    labels = np.array([1 if int(i) in poison_set else 0 for i in idxs])
    if 0 < labels.sum() < len(labels):
        try:
            out["auc"] = float(roc_auc_score(labels, scores))
        except ValueError:
            pass
        thr = np.quantile(scores, 1 - labels.mean())
        pred = (scores >= thr).astype(int)
        out["f1"] = float(f1_score(labels, pred, zero_division=0))
    return out
