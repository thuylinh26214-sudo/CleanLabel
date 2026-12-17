"""Secondary (channel-wise) victim for transfer checks.

A small per-variable Transformer encoder. It has no inter-variable graph, so
it is used only to show that a trigger crafted on the STGNN surrogate still
transfers to a different victim family. Contributions c and 5 are not meaningful
against it (no message passing); that is expected and noted in the paper.
"""
import torch
import torch.nn as nn


class SimpleTransformer(nn.Module):
    def __init__(self, N, len_in, len_out, hidden=32, n_layers=2, nhead=4):
        super().__init__()
        self.N, self.len_in, self.len_out = N, len_in, len_out
        self.embed = nn.Linear(1, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=nhead, dim_feedforward=hidden * 2,
            batch_first=True, dropout=0.0,
        )
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.readout = nn.Linear(hidden * len_in, len_out)

    def forward(self, x):          # x: (B, N, T)
        B, N, T = x.shape
        z = x.reshape(B * N, T, 1)
        z = self.embed(z)                     # (B*N, T, hid)
        z = self.enc(z)                       # (B*N, T, hid)
        z = z.reshape(B * N, -1)
        y = self.readout(z).reshape(B, N, self.len_out)
        return y
