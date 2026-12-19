"""The four attack methods, each producing (poisoned train set, test injector,
poison regions). All share the SAME victim, split, normalization, target-variable
set S, trigger/pattern length, budget epsilon and poison rate alpha_t. They also
share ONE target: the functional operator T_psi(y) = scale * y over the pattern
span (operator 'scale'). Only HOW the data is poisoned differs:

  clean     : no poison, no trigger (reference row)
  random    : fixed uniform trigger, dirty-label (future set to scale*clean)
  backtime  : BackTime's TgrGCN + bi-level, redirected to the operator target
              via OperatorAttacker
  paper_a   : clean-label gradient matching (Witches' Brew) toward the operator
              target; inputs perturbed only, labels left clean   (MAIN method)

Each returns inject_fn(data_bef_raw:(B,|S|,bef)) -> trigger_raw:(B,|S|,trigger).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from compare.backtime_adapter import (TimeDataset, OperatorAttacker, fft_compress,
                                      operator_scale_raw)
from compare.fed_utils import (new_victim, train_victim, FedWrap, _fed_forward,
                               readout_params, gm_params)
from src import gradient_matching as gm          # paperA's crafting primitives


# --------------------------------------------------------------------------- #
def _candidate_slots(n_windows, len_in, len_out, trigger_len, pattern_len):
    """Non-overlapping trigger-slot starts. The span keeps each poison event's
    input AND forecast window clear of every other event, so paper_a's clean-
    label property holds in the shared sequence (no event's input delta leaks
    into another event's label)."""
    span = len_in + len_out + trigger_len + pattern_len + 8
    lo = len_in
    hi = n_windows + len_in - pattern_len - 8
    return list(range(lo, hi, span)), span


def max_poison_events(n_windows, len_in, len_out, trigger_len, pattern_len):
    """How many non-overlapping events physically fit = the shared-sequence
    poison-rate ceiling (~1/span). Requesting more is capped (and warned)."""
    cands, _ = _candidate_slots(n_windows, len_in, len_out, trigger_len, pattern_len)
    return max(1, len(cands))


def choose_positions(mode, n_windows, len_in, len_out, trigger_len, pattern_len,
                     n_poison, seed, err_by_slot=None):
    """Pick n_poison non-overlapping slots. mode 'random' = shuffled (shared
    across methods via the seed); 'error' = highest surrogate-error first (same
    idea as the main pipeline's poison_select=error and BackTime's own choice)."""
    cands, _ = _candidate_slots(n_windows, len_in, len_out, trigger_len, pattern_len)
    if mode == "error" and err_by_slot is not None:
        cands = sorted(cands, key=lambda w: -err_by_slot.get(w, -1e18))
    else:
        rng = np.random.default_rng(1000 + seed)
        rng.shuffle(cands)
    return sorted(cands[:n_poison])


def _blank(train_arr, mean, std, device, len_in, len_out):
    return TimeDataset(train_arr, mean, std, device, len_in, len_out)


# 1. clean --------------------------------------------------------------------
def method_clean(ctx):
    return _blank(ctx["train_arr"], ctx["mean"], ctx["std"], ctx["device"],
                  ctx["len_in"], ctx["len_out"]), None, []


# 2. random  (dirty-label; post-trigger future set to scale * clean future) ---
def method_random(ctx):
    d = ctx
    train_set = _blank(d["train_arr"], d["mean"], d["std"], d["device"],
                       d["len_in"], d["len_out"])
    S = d["atk_vars"]; tgr = d["trigger_len"]; ptn = d["pattern_len"]
    rng = torch.Generator(device="cpu").manual_seed(2000 + d["seed"])
    base = (torch.rand(S.shape[0], tgr, generator=rng) * 2 - 1) * d["epsilon"] * d["std"]
    base = base.to(d["device"])

    pos = choose_positions("random", len(train_set), d["len_in"], d["len_out"],
                           tgr, ptn, d["n_poison"], d["seed"])
    pdata = train_set.poisoned_data
    clean = train_set.data
    regions = []
    for beg in pos:
        pdata[S, 0, beg:beg + tgr] = base
        ps = beg + tgr
        clean_seg = clean[S, 0, ps:ps + ptn]                        # raw clean future
        pdata[S, 0, ps:ps + ptn] = operator_scale_raw(clean_seg, d["mean"], d["scale"])
        regions.append((beg, ps + ptn))

    def inject_fn(data_bef):
        B = data_bef.shape[0]
        return base.unsqueeze(0).expand(B, -1, -1).clone()
    return train_set, inject_fn, regions


# 3. backtime  (BackTime attacker redirected to the operator target) ----------
def _backtime_config(ctx):
    return edict({
        "trigger_len": ctx["trigger_len"], "pattern_len": ctx["pattern_len"],
        "bef_tgr_len": ctx["bef_tgr_len"], "alpha_t": ctx["alpha_t"],
        "alpha_s": ctx["alpha_s"], "hidden_dim": 64, "epsilon": ctx["epsilon"],
        "attack_lr": 0.005, "lam_norm": 0.05,
        "Dataset": {"len_input": ctx["len_in"], "num_for_predict": ctx["len_out"]},
    })


def method_backtime(ctx):
    d = ctx; dev = d["device"]
    train_set = _blank(d["train_arr"], d["mean"], d["std"], dev, d["len_in"], d["len_out"])
    cfg = _backtime_config(d)
    chan = fft_compress(d["train_arr"], 200)
    dummy_pattern = torch.zeros(d["pattern_len"], device=dev)         # unused (operator overrides)
    attacker = OperatorAttacker(train_set, chan, d["atk_vars"], cfg, dummy_pattern,
                                dev, scale=d["scale"])
    attacker.set_atk_variables(d["atk_vars"])
    attacker.temporal_poison_num = d["n_poison"]      # equal poison budget across methods
                                                       # (keeps BackTime's own high-error choice)

    surrogate = new_victim(d.get("victim", "stgcn"), d["N"], dev, A=d.get("A"))
    bs, lr = d["batch_size"], d["lr"]
    train_victim(surrogate, train_set, dev, d["warmup"], lr, bs)
    attacker.set_atk_timestamp(_error_positions(surrogate, train_set, attacker, dev, bs))

    attacker.train()
    for ep in range(d["attack_epochs"]):
        attacker.sparse_inject()
        train_victim(surrogate, attacker.dataset, dev, 1, lr, bs)
        attacker.update_trigger_generator(surrogate, ep, d["attack_epochs"], use_timestamps=False)
    attacker.eval()
    attacker.sparse_inject()

    tgr, ptn = d["trigger_len"], d["pattern_len"]
    regions = [(int(b), int(b) + tgr + ptn) for b in attacker.atk_ts.tolist()]

    def inject_fn(data_bef):
        with torch.no_grad():
            return attacker.predict_trigger(data_bef)[0]
    return attacker.dataset, inject_fn, regions


@torch.no_grad()
def _error_positions(surrogate, train_set, attacker, device, batch_size):
    from compare.fed_utils import _enc_from_batch
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    pred_len = train_set.num_for_futr
    mets = []
    surrogate.eval()
    for data, ptgt, ctgt, idx in loader:
        enc = _enc_from_batch(data, device)
        out = train_set.denormalize(_fed_forward(surrogate, enc, pred_len))
        labels = ptgt.permute(0, 2, 1).to(device)
        lp = F.smooth_l1_loss(out, labels, reduction="none").mean(dim=(1, 2))
        mets.append(torch.stack([lp.cpu(), idx.cpu().float()], dim=1))
    attacker.select_atk_timestamp(mets)
    return attacker.atk_ts


# 4. paper_a  (clean-label gradient matching toward the operator target) ------
def method_paper_a(ctx):
    d = ctx; dev = d["device"]
    train_set = _blank(d["train_arr"], d["mean"], d["std"], dev, d["len_in"], d["len_out"])
    S = d["atk_vars"]; tgr, ptn = d["trigger_len"], d["pattern_len"]
    li, lo = d["len_in"], d["len_out"]; mean, std = d["mean"], d["std"]; scale = d["scale"]

    sign = (1.0 - 2.0 * (torch.arange(tgr, device=dev) % 2))    # +-+- aligned trigger
    trig_norm = d["epsilon"] * sign
    trig_raw = trig_norm * std

    def inject_fn(data_bef):
        B = data_bef.shape[0]
        return trig_raw.view(1, 1, tgr).expand(B, S.shape[0], tgr).clone()

    # strong surrogate: gradient matching only transfers from a converged model
    surrogate = new_victim(d.get("victim", "stgcn"), d["N"], dev, A=d.get("A"))
    train_victim(surrogate, train_set, dev, max(d["warmup"], d["sur_epochs"]),
                 d["lr"], d["batch_size"])
    model = FedWrap(surrogate, lo).to(dev); model.eval()
    params = gm_params(surrogate, d.get("gm_scope", "all"))      # all = full Witches' Brew

    P_clean = None
    if d["grad_orthogonal"]:
        P_clean = gm.estimate_clean_subspace(
            model, _norm_window_loader(train_set, d["batch_size"], dev),
            params, d["go_rank"], dev, max_batches=16)

    seq = train_set.poisoned_data
    steps, mlr, dbud = d["gm_steps"], d["gm_lr"], d["delta_input"]

    # position selection, mirroring the main pipeline's poison_select
    err_by_slot = None
    if d["poison_select"] == "error":                           # highest surrogate error first
        err_by_slot = {}
        with torch.no_grad():
            cands, _ = _candidate_slots(len(train_set), li, lo, tgr, ptn)
            for b in cands:
                ww = b + tgr - li
                xb = ((seq[:, 0, ww:ww + li] - mean) / std).unsqueeze(0)
                yb = ((seq[:, 0, ww + li:ww + li + lo] - mean) / std).unsqueeze(0)
                err_by_slot[b] = (model(xb) - yb).abs().mean().item()
    pos = choose_positions(d["poison_select"], len(train_set), li, lo, tgr, ptn,
                           d["n_poison"], d["seed"], err_by_slot)

    regions = []
    for beg in pos:
        w0 = beg + tgr - li                                      # input window start
        x = (seq[:, 0, w0:w0 + li].unsqueeze(0) - mean) / std    # (1,N,li) norm
        y = (seq[:, 0, w0 + li:w0 + li + lo].unsqueeze(0) - mean) / std
        delta = _craft_delta(model, x, y, S, tgr, ptn, trig_norm, scale,
                             params, P_clean, d["go_rho"], steps, mlr, dbud,
                             restarts=d["gm_restarts"])
        seq[S, 0, w0:w0 + li] += (delta[0, S] * std)             # clean-label: inputs only
        regions.append((w0, w0 + li))
    return train_set, inject_fn, regions


def _craft_delta(model, x, y, S, tgr, ptn, trig_norm, scale, params,
                 P_clean, rho, steps, lr, budget, restarts=1):
    """One window. Clean-label gradient matching toward T_psi(y)=scale*y.
    restarts: keep the delta with the best final match over N inits (as in the
    main pipeline's craft_clean_label_delta)."""
    x_trig = x.clone()
    x_trig[:, S, -tgr:] = x_trig[:, S, -tgr:] + trig_norm.view(1, 1, tgr)
    tgt_norm = scale * y[:, S, :ptn]                             # operator target (normalized)
    loss_atk = F.mse_loss(model(x_trig)[:, S, :ptn], tgt_norm)
    g_atk = gm._grad_vec(loss_atk, params, create_graph=False).detach()
    g_atk = g_atk / (g_atk.norm() + 1e-12)

    best_delta, best_match = None, float("inf")
    for r in range(max(1, restarts)):
        delta = (torch.zeros_like(x) if r == 0
                 else (torch.rand_like(x) * 2 - 1) * budget).requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=lr)
        last = None
        for _ in range(steps):
            opt.zero_grad()
            g_poison = gm._grad_vec(F.mse_loss(model(x + delta), y), params, create_graph=True)
            g_poison_n = g_poison / (g_poison.norm() + 1e-12)
            match = 1.0 - (g_poison_n * g_atk).sum()
            obj = match
            if P_clean is not None:
                obj = obj + 5.0 * F.relu((P_clean.T @ g_poison_n).norm() - rho)
            obj.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-budget, budget)
            last = float(match.detach())
        if last is not None and last < best_match:
            best_match, best_delta = last, delta.detach().clone()
    return best_delta


def _norm_window_loader(train_set, batch_size, device):
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    for data, ptgt, ctgt, idx in loader:
        x = data.squeeze(2).to(device)
        y = ((ctgt - train_set.mean) / train_set.std).to(device)
        yield x, y, y, idx


METHODS = {
    "clean": method_clean,
    "random": method_random,
    "backtime": method_backtime,
    "paper_a": method_paper_a,
}
