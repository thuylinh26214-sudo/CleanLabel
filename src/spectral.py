"""Contribution 4: spectral-certified stealth.

D_spec is a differentiable distance between the trigger's short-time power
spectral density (PSD) and the local window's PSD. Minimizing it keeps the
trigger inside the data's frequency signature, so a detector that inspects the
spectrum (spectral-signature, periodicity) gains little advantage.

Detectability bound (certificate): for a detector whose statistic is the PSD,
total-variation distance between the two PSD distributions upper-bounds the
detector's advantage,

    adv(detector) <= TV(PSD_trigger, PSD_data) <= f(epsilon),

by Pinsker's inequality TV <= sqrt(KL/2). We report the realized KL (or W2) so
the certificate can be read off directly. This is the special case of the
paper's geometric thesis with "detection subspace = top spectral components".
"""
import torch


def _psd(x, n_fft):
    """Average PSD over sliding frames. x: (..., L). Returns (..., n_fft//2+1)."""
    L = x.shape[-1]
    n_fft = min(n_fft, L)
    frames = []
    step = max(1, n_fft // 2)
    starts = list(range(0, L - n_fft + 1, step))
    if starts[-1] != L - n_fft:
        starts.append(L - n_fft)            # cover the tail, where the trigger sits
    for i in starts:
        seg = x[..., i:i + n_fft]
        win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
        f = torch.fft.rfft(seg * win, dim=-1)
        frames.append((f.real ** 2 + f.imag ** 2))
    psd = torch.stack(frames, dim=0).mean(0)
    psd = psd / (psd.sum(dim=-1, keepdim=True) + 1e-12)   # as a distribution
    return psd


def spectral_distance(poisoned, clean, n_fft=8, metric="kl"):
    """PSD distance between a triggered segment and its clean counterpart.

    poisoned, clean: (..., L), the same time span. Returns scalar distance.
    """
    pt = _psd(poisoned, n_fft)
    pc = _psd(clean, n_fft).detach()      # match the data's spectrum, don't move it
    if metric == "kl":
        d = (pt * (torch.log(pt + 1e-12) - torch.log(pc + 1e-12))).sum(-1)
    elif metric == "w2":
        # 1-D Wasserstein over the sorted cumulative PSD
        d = ((torch.cumsum(pt, -1) - torch.cumsum(pc, -1)) ** 2).sum(-1)
    else:
        raise ValueError(metric)
    return d.mean()


def detectability_bound(kl_value):
    """Pinsker: TV <= sqrt(KL/2). Upper bound on a PSD-based detector's advantage."""
    return float((0.5 * max(kl_value, 0.0)) ** 0.5)
