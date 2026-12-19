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


def select_gm_params(model, scope="all"):
    """Parameter slice gradient matching aligns on.

    The slice is the single biggest lever on clean-label strength. BackTime-era
    code matched only the final linear ("readout"), which is cheap but weak:
    the poison could only steer a sliver of the gradient. Witches' Brew matches
    the WHOLE network ("all"), giving a much stronger (and standard) signal.

      readout : only the final Linear            (weakest, cheapest)
      last    : the last block + readout          (middle ground)
      all     : every trainable parameter         (full Witches' Brew, strongest)
    """
    if scope == "all":
        return [p for p in model.parameters() if p.requires_grad]
    if scope == "readout":
        return list(model.readout.parameters())
    if scope == "last":
        ps = list(model.readout.parameters())
        for name in ("tconv", "t2", "block2", "gconv"):      # last temporal/graph block
            mod = getattr(model, name, None)
            if mod is not None:
                return list(mod.parameters()) + ps
        return ps
    raise ValueError(f"unknown param_scope {scope!r}")


def principal_angles_deg(U, V):
    """Principal angles (degrees, ascending) between col-spaces of U and V.

    cos(theta_k) = singular values of Uq^T Vq, where Uq, Vq have orthonormal
    columns. The SMALLEST angle is the paper's Condition-1 central quantity:
    small = the backdoor direction overlaps what the detector inspects (hard to
    be both learnable and stealthy); large = they are geometrically separated
    (feasible).
    """
    Uq, _ = torch.linalg.qr(U)
    Vq, _ = torch.linalg.qr(V)
    s = torch.linalg.svdvals(Uq.t() @ Vq).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(s))


def craft_clean_label_delta(model, x, y_clean, trigger_apply, operator,
                            atk_vars, pattern_len, delta_budget, params,
                            P_clean=None, rho=0.05, steps=60, lr=0.05,
                            restarts=1, device="cpu"):
    """Craft delta for ONE batch of windows. Returns delta (same shape as x).

    trigger_apply(x) -> triggered input (x (+) g) on the target variables.
    operator -> T_psi, applied to the normalized clean future.
    P_clean -> (P, r) orthonormal basis of the clean-gradient subspace, or None.
    restarts -> independent inits; the delta with the best final gradient match
                is kept (a cheap, standard way to escape bad local minima).
    """
    model.eval()

    # backdoor (target) gradient: fixed across restarts and inner steps
    x_trig = trigger_apply(x.detach())
    y_tgt = y_clean.detach().clone()
    y_tgt[:, atk_vars, :pattern_len] = operator(
        y_clean[:, atk_vars, :pattern_len].transpose(1, 2)
    ).transpose(1, 2)
    pred_trig = model(x_trig)
    loss_atk = F.mse_loss(pred_trig[:, atk_vars], y_tgt[:, atk_vars])
    g_atk = _grad_vec(loss_atk, params, create_graph=False).detach()
    g_atk = g_atk / (g_atk.norm() + 1e-12)

    best_delta, best_match = None, float("inf")
    for r in range(max(1, restarts)):
        if r == 0:
            delta = torch.zeros_like(x, requires_grad=True)
        else:                                    # random init in the budget box
            delta = ((torch.rand_like(x) * 2 - 1) * delta_budget).requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=lr)
        last_match = None
        for _ in range(steps):
            opt.zero_grad()
            pred = model(x + delta)
            loss_clean = F.mse_loss(pred, y_clean)
            g_poison = _grad_vec(loss_clean, params, create_graph=True)
            g_poison_n = g_poison / (g_poison.norm() + 1e-12)

            match = 1.0 - (g_poison_n * g_atk).sum()        # cosine matching
            obj = match
            if P_clean is not None:
                proj = P_clean.T @ g_poison_n                # (r,)
                obj = obj + 5.0 * F.relu(proj.norm() - rho)  # contribution b
            obj.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-delta_budget, delta_budget)
            last_match = float(match.detach())

        if last_match is not None and last_match < best_match:
            best_match, best_delta = last_match, delta.detach().clone()

    return best_delta
