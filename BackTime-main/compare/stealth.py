"""Stealthiness metric (BackTime Table 4): F1 + ROC-AUC of an anomaly detector.

Methodology, identical for every method so the numbers are comparable:
  1. Slide windows over the series. A detector sees each input window.
  2. Train an UNSUPERVISED detector on the CLEAN TEST windows (no poison),
     exactly as BackTime does ("train the detector on the clean test set").
  3. Score every POISONED TRAIN window by reconstruction error.
  4. Label a window positive if its span overlaps a modified region of that
     method (the `poison_regions` each method returns).
  5. Report ROC-AUC (threshold-free) and F1 (threshold at the true poison rate),
     plus the positive rate, so F1 is read against the right baseline.

Attacker view: AUC ~ 0.5 and low F1 == stealthy (the detector cannot tell poison
from clean). This is a USAD-style reconstruction autoencoder; it follows the
paper's protocol but is not the exact GDN/USAD network. Swap in the real
detectors here if you need those specific numbers.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score


class _AE(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden // 4), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(hidden // 4, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _window_matrix(series_1NT, len_in, len_out, S, mean, std, idxs):
    """Flattened, normalized input windows over the target variables S.

    series_1NT: (N, 1, T) raw. Returns (len(idxs), |S|*len_in).
    Restricting to S keeps the detector focused where the poison actually is
    (and keeps memory bounded for large N).
    """
    N = series_1NT.shape[0]
    T = series_1NT.shape[-1]
    seq = series_1NT[:, 0, :]                                  # (N, T)
    S = S.to(seq.device)
    rows = []
    for w in idxs:
        win = seq[S, w:w + len_in]                            # (|S|, len_in)
        rows.append(win.reshape(-1))
    X = torch.stack(rows, 0)
    return (X - mean) / std


def _labels(idxs, regions, len_in):
    """1 if window [w, w+len_in) overlaps any modified region."""
    y = np.zeros(len(idxs), dtype=np.int64)
    for i, w in enumerate(idxs):
        a, b = w, w + len_in
        for (ra, rb) in regions:
            if a < rb and ra < b:
                y[i] = 1
                break
    return y


@torch.no_grad()
def _scores(ae, X):
    rec = ae(X)
    return ((rec - X) ** 2).mean(dim=1).cpu().numpy()


def stealth_f1_auc(poisoned_train, clean_test, regions, S, mean, std,
                   len_in, len_out, device, max_windows=4000,
                   epochs=30, seed=0):
    """Return (f1, auc, pos_rate). Needs >=1 poisoned window to be defined."""
    if len(regions) == 0:
        return float("nan"), float("nan"), 0.0

    torch.manual_seed(seed)
    Ttr = poisoned_train.data.shape[-1]
    Tte = clean_test.data.shape[-1]
    n_tr = Ttr - len_in - len_out + 1
    n_te = Tte - len_in - len_out + 1

    # subsample windows (keep ALL poisoned ones so the metric is well defined)
    rng = np.random.default_rng(seed)
    all_tr = np.arange(n_tr)
    y_all = _labels(all_tr, regions, len_in)
    pos_idx = all_tr[y_all == 1]
    neg_idx = all_tr[y_all == 0]
    n_neg = min(len(neg_idx), max(max_windows - len(pos_idx), len(pos_idx) * 4))
    neg_keep = rng.choice(neg_idx, size=n_neg, replace=False)
    tr_idx = np.sort(np.concatenate([pos_idx, neg_keep]))
    te_idx = np.sort(rng.choice(n_te, size=min(n_te, max_windows), replace=False))

    Xtr = _window_matrix(poisoned_train.poisoned_data, len_in, len_out, S, mean, std, tr_idx)
    Xte = _window_matrix(clean_test.data, len_in, len_out, S, mean, std, te_idx)
    ytr = _labels(tr_idx, regions, len_in)

    ae = _AE(Xtr.shape[1]).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    bs = 256
    for _ in range(epochs):                                   # train on CLEAN test
        perm = torch.randperm(Xte.shape[0], device=device)
        for i in range(0, Xte.shape[0], bs):
            b = Xte[perm[i:i + bs]]
            opt.zero_grad()
            loss = ((ae(b) - b) ** 2).mean()
            loss.backward()
            opt.step()

    ae.eval()
    s = _scores(ae, Xtr)                                       # score poisoned train
    auc = float(roc_auc_score(ytr, s))
    pos_rate = float(ytr.mean())
    thr = np.quantile(s, 1.0 - pos_rate)                      # flag top pos_rate as anomalies
    pred = (s >= thr).astype(np.int64)
    f1 = float(f1_score(ytr, pred, zero_division=0))
    return f1, auc, pos_rate
