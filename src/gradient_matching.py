"""Contributions 3 (clean-label) and b (gradient-orthogonal evasion).

Clean-label backdoor via gradient matching (Witches' Brew / Sleeper Agent),
adapted to sequence regression with a functional target operator.

Goal: find an input perturbation delta (labels untouched) so that a model
trained on (x+delta, y_clean) behaves, at the triggered input (x (+) g), as if
it had been trained toward T_psi(y). We align the two gradients:

    delta* = argmin_{||delta||_inf <= Delta}
             1 - cos( grad_theta L_clean(f(x+delta), y_clean),
                      grad_theta L_atk (f(x (+) g),  T_psi(y)) )

Contribution b adds a soft constraint that the poison gradient has little mass
in the top-r clean-gradient subspace P_clean (where spectral-signature defenses
look), penalizing ||P_clean g_poison||_2 toward rho.

Notes on scope: this is a single-restart, first-order implementation sized to
run on CPU. It operates on the flattened gradient of the readout parameters
(the cheapest informative slice) rather than the full parameter vector; the
`param_filter` argument lets you widen that.
"""
import torch
import torch.nn.functional as F


def _grad_vec(loss, params, create_graph):
    grads = torch.autograd.grad(loss, params, create_graph=create_graph,
                                retain_graph=True, allow_unused=True)
    flat = []
    for g in grads:
        if g is None:
            continue
        flat.append(g.reshape(-1))
    return torch.cat(flat)


def estimate_clean_subspace(model, loader, params, rank, device, max_batches=16):
    """Top-r eigenvectors of the clean per-batch gradient covariance -> P_clean.

    Returns a matrix V of shape (P, r) with orthonormal columns. Spectral-
    signature defenses flag poison as an outlier along these directions, so
    contribution b projects the poison gradient off them.
    """
    model.eval()
    G = []
    for bi, (x, y, y_clean, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = F.mse_loss(pred, y)
        gv = _grad_vec(loss, params, create_graph=False).detach()
        G.append(gv)
    G = torch.stack(G, 0)                        # (B, P)
    G = G - G.mean(0, keepdim=True)
    # economy SVD: right singular vectors are covariance eigenvectors
    try:
        U, Sv, Vh = torch.linalg.svd(G, full_matrices=False)
        V = Vh[:rank].T                          # (P, r)
    except RuntimeError:
        V = torch.eye(G.shape[1], device=device)[:, :rank]
    return V.detach()


def craft_clean_label_delta(model, x, y_clean, trigger_apply, operator,
                            atk_vars, pattern_len, delta_budget, params,
                            P_clean=None, rho=0.05, steps=60, lr=0.05,
                            device="cpu"):
    """Craft delta for ONE batch of windows. Returns delta (same shape as x).

    trigger_apply(x) -> triggered input (x (+) g) on the target variables.
    operator -> T_psi, applied to the normalized clean future.
    P_clean -> (P, r) orthonormal basis of the clean-gradient subspace, or None.
    """
    model.eval()
    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    # backdoor (target) gradient: fixed across the inner loop
    x_trig = trigger_apply(x.detach())
    y_tgt = y_clean.detach().clone()
    y_tgt[:, atk_vars, :pattern_len] = operator(
        y_clean[:, atk_vars, :pattern_len].transpose(1, 2)
    ).transpose(1, 2)
    pred_trig = model(x_trig)
    loss_atk = F.mse_loss(pred_trig[:, atk_vars], y_tgt[:, atk_vars])
    g_atk = _grad_vec(loss_atk, params, create_graph=False).detach()
    g_atk = g_atk / (g_atk.norm() + 1e-12)

    for _ in range(steps):
        opt.zero_grad()
        xp = x + delta
        pred = model(xp)
        loss_clean = F.mse_loss(pred, y_clean)
        g_poison = _grad_vec(loss_clean, params, create_graph=True)
        g_poison_n = g_poison / (g_poison.norm() + 1e-12)

        match = 1.0 - (g_poison_n * g_atk).sum()        # cosine matching
        obj = match
        if P_clean is not None:
            proj = P_clean.T @ g_poison_n                # (r,)
            pen = F.relu(proj.norm() - rho)              # contribution b
            obj = obj + 5.0 * pen
        obj.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-delta_budget, delta_budget)

    return delta.detach()
