"""The adaptive trigger generator.

A GCN over the target-variable subgraph produces, for each target variable, a
scalar coefficient. The emitted trigger is  coeff * basis_vector  (contribution
c), with the amplitude capped by tanh * delta_trigger (BackTime's stealth cap,
kept) and its spectrum regularized toward the local window by D_spec
(contribution 4, applied in the loss, not here).

Shapes:
  context: (S, bef_tgr_len)  recent history before the trigger (normalized)
  -> trigger: (S, trigger_len)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .orthogonal import make_orthogonal_basis


class TriggerGenerator(nn.Module):
    def __init__(self, num_vars, bef_len, trigger_len, A_sub, delta_trigger,
                 hidden=64, use_basis=True, device="cpu", seed=0):
        super().__init__()
        self.S = num_vars
        self.bef_len = bef_len
        self.trigger_len = trigger_len
        self.delta = delta_trigger
        self.use_basis = use_basis
        self.register_buffer("A_hat", _norm(A_sub))
        self.enc = nn.Linear(bef_len, hidden)
        self.gc = nn.Linear(hidden, hidden)
        # if using an orthogonal basis, the head emits ONE coefficient per
        # variable; otherwise it emits the full trigger_len vector directly.
        out_dim = 1 if use_basis else trigger_len
        self.head = nn.Linear(hidden, out_dim)
        if use_basis:
            U = make_orthogonal_basis(num_vars, trigger_len, device, seed=seed)
            self.register_buffer("U", U)        # (S, trigger_len), rows orthonormal
        # start near zero so early triggers are small
        nn.init.zeros_(self.head.weight)
        nn.init.uniform_(self.head.bias, -0.05, 0.05)

    def forward(self, context):
        # context: (S, bef_len)
        h = F.relu(self.enc(context))                 # (S, hid)
        hg = self.A_hat @ h                            # message passing
        h = F.relu(self.gc(hg) + h)
        out = self.head(h)                             # (S,1) or (S,trigger_len)
        if self.use_basis:
            coeff = torch.tanh(out)                    # (S,1) in (-1,1)
            trig = coeff * self.U                      # (S, trigger_len)
            trig = self.delta * trig                   # amplitude budget
        else:
            trig = self.delta * torch.tanh(out)        # (S, trigger_len)
        return trig


def _norm(A):
    A = A + torch.eye(A.shape[0], device=A.device)
    d = A.sum(1)
    dinv = torch.pow(d, -0.5)
    dinv[torch.isinf(dinv)] = 0.0
    D = torch.diag(dinv)
    return D @ A @ D
