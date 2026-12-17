"""Spatio-temporal GNN victim (STGCN-style).

This is the victim class Paper A targets: one with explicit inter-variable
message passing, which is exactly what contributions c (orthogonal bases) and 5
(graph-influence seeds) exercise and which BackTime's Transformer victims lack.

Architecture: temporal 1-D conv -> graph convolution over the learned/static
adjacency -> temporal conv -> linear readout to the horizon. Deliberately small
and fully differentiable so gradient matching can backprop through it.

Input  x: (B, N, len_in)   normalized
Output y: (B, N, len_out)  normalized
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalized_adj(A):
    A = A + torch.eye(A.shape[0], device=A.device)
    d = A.sum(1)
    dinv = torch.pow(d, -0.5)
    dinv[torch.isinf(dinv)] = 0.0
    D = torch.diag(dinv)
    return D @ A @ D


class TemporalConv(nn.Module):
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, (1, k), padding=(0, k // 2))

    def forward(self, x):          # x: (B, C, N, T)
        return F.relu(self.conv(x))


class STGNN(nn.Module):
    def __init__(self, N, len_in, len_out, A, hidden=32, n_layers=2):
        super().__init__()
        self.N, self.len_in, self.len_out = N, len_in, len_out
        self.register_buffer("A_hat", normalized_adj(A.detach().clone()))
        self.in_proj = TemporalConv(1, hidden)
        self.gconv = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(n_layers)]
        )
        self.tconv = TemporalConv(hidden, hidden)
        self.readout = nn.Linear(hidden * len_in, len_out)

    def forward(self, x):
        # x: (B, N, T) -> (B, 1, N, T)
        B = x.shape[0]
        h = self.in_proj(x.unsqueeze(1))              # (B, hid, N, T)
        for lin in self.gconv:
            # message passing over variables: (B,hid,N,T) x A_hat on N
            hg = torch.einsum("nm,bcmt->bcnt", self.A_hat, h)
            h = F.relu(lin(hg.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + h)
        h = self.tconv(h)                              # (B, hid, N, T)
        h = h.permute(0, 2, 1, 3).reshape(B, self.N, -1)   # (B, N, hid*T)
        return self.readout(h)                         # (B, N, len_out)
