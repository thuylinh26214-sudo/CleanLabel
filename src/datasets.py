"""Data loading and the clean-label poisoning container.

Key difference from BackTime (contribution 3): poisoning edits the training
INPUTS only (`window_delta`), and the training labels are the true clean
futures. A dirty-label switch is kept purely as an ablation so the clean-label
cost can be isolated.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def _auto_root(name="PEMS03"):
    """First candidate data dir that actually contains <name>/<name>.npz."""
    cands = [
        os.path.join(os.path.dirname(__file__), "..", "data"),
        "/home/claude/thuylinh26214-sudo/backdoortime/data",
    ]
    for c in cands:
        if os.path.exists(os.path.join(c, name, f"{name}.npz")):
            return os.path.abspath(c)
    return os.path.abspath(cands[0])


def load_pems(name, root=None, max_vars=None, max_time=None):
    """Return raw array (T, N) of the first channel, plus train mean/std."""
    root = root or _auto_root(name)
    path = os.path.join(root, name, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Set data.root in the config.")
    arr = np.load(path)["data"]            # (T, N, C)
    if arr.ndim == 3:
        arr = arr[:, :, 0]                 # first channel (flow)
    arr = arr.astype(np.float32)           # (T, N)
    if max_time:
        arr = arr[:max_time]
    if max_vars:
        arr = arr[:, :max_vars]
    T = arr.shape[0]
    ntr = int(0.6 * T)
    mean = float(arr[:ntr].mean())
    std = float(arr[:ntr].std() + 1e-8)
    return arr, mean, std


def correlation_graph(train_arr, topk_freq=None):
    """Static inter-variable graph from low-frequency DFT features.

    Mirrors BackTime's intuition (correlated variables share long-scale
    structure) but is reused here as the propagation graph that contribution 5
    runs influence-maximization on.
    """
    x = train_arr.T                         # (N, T)
    f = np.fft.rfft(x, axis=1)
    k = topk_freq or min(64, f.shape[1])
    feat = np.concatenate([np.abs(f[:, :k]), np.angle(f[:, :k])], axis=1)
    feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    A = feat @ feat.T                       # cosine similarity
    np.fill_diagonal(A, 1.0)
    A = np.clip(A, 0.0, None)
    return A.astype(np.float32), feat.astype(np.float32)


class ForecastWindows(Dataset):
    """Sliding windows over a (N, T) series, normalized.

    Poison is stored per window, matching the threat model ("a fraction of
    input windows"): `window_delta[idx]` is added to that window's input only,
    so overlapping windows neither share nor overwrite each other's poison.
    Labels stay the true clean future unless `window_labels` (the dirty-label
    ablation) overrides them.
    """

    def __init__(self, series, mean, std, len_in, len_out, device):
        self.series = torch.tensor(series.T, dtype=torch.float32, device=device)  # (N, T)
        self.N, self.T = self.series.shape
        self.mean, self.std = mean, std
        self.len_in, self.len_out = len_in, len_out
        self.device = device
        self.window_delta = {}      # idx -> (N, len_in), raw units; contribution 3 lives here
        self.window_labels = {}     # idx -> (N, len_out), raw units; dirty-label ablation only

    def __len__(self):
        return self.T - self.len_in - self.len_out + 1

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

    def __getitem__(self, idx):
        i0, i1 = idx, idx + self.len_in
        i2 = i1 + self.len_out
        x = self.series[:, i0:i1]
        if idx in self.window_delta:
            x = x + self.window_delta[idx]
        y_clean = self.series[:, i1:i2]
        y = self.window_labels.get(idx, y_clean)
        return self.normalize(x), self.normalize(y), self.normalize(y_clean), idx


def build_datasets(cfg, device):
    d = cfg.data
    mv = cfg.get("_smoke_max_vars")
    mt = cfg.get("_smoke_max_time")
    arr, mean, std = load_pems(d.dataset, d.root, max_vars=mv, max_time=mt)
    T = arr.shape[0]
    ntr, nval = int(d.train_ratio * T), int((d.train_ratio + d.val_ratio) * T)
    train_arr, val_arr, test_arr = arr[:ntr], arr[ntr:nval], arr[nval:]

    A, feat = correlation_graph(train_arr)
    sets = {
        "train": ForecastWindows(train_arr, mean, std, d.len_input, d.len_output, device),
        "val": ForecastWindows(val_arr, mean, std, d.len_input, d.len_output, device),
        "test": ForecastWindows(test_arr, mean, std, d.len_input, d.len_output, device),
    }
    graph = {
        "A": torch.tensor(A, device=device),
        "feat": torch.tensor(feat, device=device),
        "mean": mean, "std": std,
        "N": train_arr.shape[1],
    }
    return sets, graph
