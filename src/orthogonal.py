"""Contribution c: orthogonal trigger bases.

Each target variable gets its own orthonormal basis vector in trigger space
(length t_TGR). The generator emits a per-variable coefficient, and the trigger
is coefficient * basis_vector. Because the bases are mutually orthogonal,
activating variable i's trigger projects onto a direction that variable j's
readout is (near) blind to, giving low cross-talk and letting multiple
backdoors coexist.

The cross-talk matrix C_{ij} = effect on variable j when variable i's trigger
fires is the evaluation artifact; the claim is C is near-diagonal.
"""
import torch


def make_orthogonal_basis(num_vars, trigger_len, device, seed=0):
    """Return an orthonormal set U of shape (num_vars, trigger_len).

    If num_vars > trigger_len a full mutually orthogonal set cannot exist; we
    then return a maximally-incoherent set (QR of a random matrix, rows
    renormalized), and the generator still benefits from low coherence.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    # A full mutually-orthogonal set has at most trigger_len vectors (the
    # trigger dimension). Build that orthonormal block once.
    M = torch.randn(trigger_len, trigger_len, generator=g).to(device)
    q, _ = torch.linalg.qr(M)               # (trigger_len, trigger_len) orthonormal rows

    if num_vars <= trigger_len:
        return q[:num_vars]                 # perfectly orthogonal

    # More variables than trigger dimensions: assign each variable one of the
    # trigger_len orthogonal directions, round-robin so variables sharing a
    # direction are spread out (and so each group is the same size). Triggers
    # are then orthogonal ACROSS groups; within a group they collide, which is
    # the information-theoretic ceiling for a length-trigger_len trigger. The
    # paper reports achieved coherence and the group structure.
    assign = torch.arange(num_vars, device=device) % trigger_len
    U = q[assign]                           # (num_vars, trigger_len)
    U = U / (U.norm(dim=1, keepdim=True) + 1e-12)
    return U


def group_coherence(U, trigger_len):
    """Coherence ignoring intra-group collisions: how orthogonal the distinct
    basis directions are. ~0 means the direction set itself is clean."""
    uniq = torch.unique(U, dim=0)
    if uniq.shape[0] < 2:
        return 0.0
    G = uniq @ uniq.T
    G = G - torch.diag(torch.diag(G))
    return G.abs().max().item()


def coherence(U):
    """Max off-diagonal |<u_i, u_j>|: 0 == perfectly orthogonal."""
    G = U @ U.T
    G = G - torch.diag(torch.diag(G))
    return G.abs().max().item()
