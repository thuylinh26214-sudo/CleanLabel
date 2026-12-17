"""Standard STGCN victim (Yu, Yin, Zhu, IJCAI 2018), compact form.

This is one of the plan's headline victims (Section 4): a spatio-temporal GNN
with *gated* temporal convolutions and *Chebyshev* graph convolution, a richer
message-passing stack than the minimal `stgnn` here. It is used to test whether
the clean-label ceiling and the Condition-1 principal angle hold across GNN
architectures, not just the compact stand-in.

Architecture: two ST-Conv blocks, each [gated temporal conv -> Chebyshev graph
conv -> gated temporal conv], then a linear readout to the horizon. Time length
is preserved (padded) so the readout sees hidden*len_in features per node.

Exposes `self.readout` (the final Linear) so the gradient-matching parameter
slice and the Condition-1 subspace measurement apply unchanged.

Input  x: (B, N, len_in)   normalized
Output y: (B, N, len_out)  normalized
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cheb_supports(A, K):
    """K Chebyshev basis operators T_k(L_tilde), each (N, N)."""
    N = A.shape[0]
    I = torch.eye(N, device=A.device)
    A_hat = A + I
    d = A_hat.sum(1)
    dinv = torch.pow(d, -0.5)
    dinv[torch.isinf(dinv)] = 0.0
    P = torch.diag(dinv) @ A_hat @ torch.diag(dinv)   # sym-normalized adjacency
    L = I - P                                          # normalized Laplacian, eig in [0,2]
    Lt = L - I                                         # scaled: 2L/lmax - I with lmax=2
    Ts = [I, Lt]
    for _ in range(2, K):
        Ts.append(2 * Lt @ Ts[-1] - Ts[-2])
    return torch.stack(Ts[:K], 0)                      # (K, N, N)


class TemporalGatedConv(nn.Module):
    """1-D conv over time with a GLU gate (STGCN's temporal unit)."""
    def __init__(self, cin, cout, kt=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, 2 * cout, (1, kt), padding=(0, kt // 2))

    def forward(self, x):                              # (B, C, N, T)
        p, q = self.conv(x).chunk(2, dim=1)
        return p * torch.sigmoid(q)


class ChebGraphConv(nn.Module):
    """Chebyshev graph convolution; per-k propagation summed (memory-light)."""
    def __init__(self, cin, cout, K):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(cin, cout) for _ in range(K)])

    def forward(self, x, Ts):                          # x (B,C,N,T), Ts (K,N,N)
        out = 0.0
        for k, lin in enumerate(self.lins):
            hk = torch.einsum("nm,bcmt->bcnt", Ts[k], x)          # mix over nodes
            out = out + lin(hk.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return out                                     # (B, cout, N, T)


class STConvBlock(nn.Module):
    def __init__(self, cin, c, K):
        super().__init__()
        self.t1 = TemporalGatedConv(cin, c)
        self.g = ChebGraphConv(c, c, K)
        self.t2 = TemporalGatedConv(c, c)

    def forward(self, x, Ts):
        x = self.t1(x)
        x = F.relu(self.g(x, Ts))
        return self.t2(x)


class STGCN(nn.Module):
    def __init__(self, N, len_in, len_out, A, hidden=32, n_layers=2, K=3):
        super().__init__()
        self.N, self.len_in, self.len_out = N, len_in, len_out
        self.register_buffer("Ts", cheb_supports(A.detach().clone(), K))
        self.block1 = STConvBlock(1, hidden, K)
        self.block2 = STConvBlock(hidden, hidden, K)
        self.readout = nn.Linear(hidden * len_in, len_out)

    def forward(self, x):                              # (B, N, T)
        B = x.shape[0]
        h = x.unsqueeze(1)                             # (B, 1, N, T)
        h = self.block1(h, self.Ts)
        h = self.block2(h, self.Ts)                    # (B, hid, N, T)
        h = h.permute(0, 2, 1, 3).reshape(B, self.N, -1)   # (B, N, hid*T)
        return self.readout(h)
