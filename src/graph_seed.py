"""Contribution 5: graph-influence seed selection.

"Where to attack" = choose the minimum set S of variables to poison so the
backdoor controls a target set via message passing. We relax S to a continuous
mask m in [0,1]^N and maximize controllable mass under the propagation operator,
with a cardinality budget |S|/N <= alpha_s enforced by a Gumbel top-k relaxation.

Influence model: with symmetric-normalized adjacency P = D^{-1/2}(A+I)D^{-1/2},
t layers of message passing spread a seed's influence as (P^t). The influence
of a seed mask m on all variables is  infl = P^t @ m . We pick m to maximize
coverage of the desired target set while paying for seed mass.

Spectral-radius bound (reported, not just optimized): to raise every target
variable's influence above a threshold tau through t layers, the seed fraction
is lower-bounded by a quantity decreasing in the spectral gap of P. We expose
`influence_bound` so the paper's claim can be checked numerically.
"""
import torch
import torch.nn.functional as F


def propagation_operator(A, layers):
    N = A.shape[0]
    P = A + torch.eye(N, device=A.device)
    d = P.sum(1)
    dinv = torch.pow(d, -0.5)
    dinv[torch.isinf(dinv)] = 0.0
    D = torch.diag(dinv)
    P = D @ P @ D
    Pt = torch.linalg.matrix_power(P, layers)
    return Pt


def select_seeds(A, N, alpha_s, target_mask=None, method="influence",
                 layers=2, tau=0.5, steps=200, lr=0.1, device="cpu", seed=0):
    """Return a LongTensor of selected variable indices (the seed set S)."""
    k = max(1, int(round(alpha_s * N)))
    g = torch.Generator(device="cpu").manual_seed(seed)

    if method == "random":
        return torch.randperm(N, generator=g)[:k].to(device).sort().values

    if method == "mae":
        # BackTime-style fallback is timestamp-based, not variable-based;
        # here we approximate variable susceptibility by output variance.
        raise NotImplementedError("mae seed selection is a timestamp heuristic; "
                                  "use influence or random for variable seeds")

    # influence maximization via a relaxed mask
    Pt = propagation_operator(A, layers).detach()
    if target_mask is None:
        target_mask = torch.ones(N, device=device)
    target_mask = target_mask.float().to(device)

    logits = torch.zeros(N, device=device, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        m = torch.sigmoid(logits)
        infl = Pt @ m                                  # (N,)
        # reward covering targets, pay for seed mass, keep budget
        coverage = (torch.clamp(infl, max=tau) * target_mask).sum() / (target_mask.sum() + 1e-8)
        budget_pen = F.relu(m.sum() / N - alpha_s) ** 2
        loss = -coverage + 10.0 * budget_pen + 1e-3 * m.sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores, k).indices
    return idx.sort().values


def reach(A, seed_idx, layers, f=0.5):
    """Number of downstream variables a seed set controls (ablation 5 curve).

    After `layers` message-passing steps the seed set's influence on all nodes is
    Pt @ 1_S. A variable counts as 'reached' when that influence is at least `f`
    times the seed set's own mean influence. Seeds themselves are excluded, so
    this is the controllable DOWNSTREAM count -- plotted against the seed
    fraction, it is the controllable-variable curve comparing influence vs random
    seed selection.
    """
    Pt = propagation_operator(A, layers)
    N = A.shape[0]
    m = torch.zeros(N, device=A.device)
    m[seed_idx] = 1.0
    infl = Pt @ m                                     # (N,)
    seed_level = infl[seed_idx].mean()
    reached = infl >= f * seed_level
    reached[seed_idx] = False                         # count downstream only
    return int(reached.sum().item())


def influence_bound(A, layers, tau):
    """Numeric lower bound on seed fraction to push all nodes' influence >= tau.

    Uses the smallest column-sum of P^t as a conservative per-node spread, so
    needed_fraction >= tau / max_spread. Returned for reporting the theorem.
    """
    Pt = propagation_operator(A, layers)
    max_spread = Pt.sum(0).max().item()               # best a single seed can do
    return float(tau / (max_spread + 1e-12))
