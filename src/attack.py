"""Attack orchestrator: wires contributions 2,3,4,5,b,c into one pipeline.

Pipeline per the paper:
  1. pick target variables S by graph influence          (contribution 5)
  2. build the trigger generator with orthogonal bases   (contribution c)
  3. train the generator with a functional-target attack (contribution 2)
     loss plus a spectral-stealth penalty                (contribution 4)
  4. select poison timestamps (highest surrogate error)
  5. craft clean-label input perturbations delta by
     gradient matching with the P_clean projection       (contributions 3, b)

The orchestrator exposes `trigger_apply` (used in crafting, training and eval)
and fills `train_set.window_delta` in place (clean-label), leaving labels alone.
A dirty-label switch writes the target into labels instead, for the ablation.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .trigger_generator import TriggerGenerator
from .operators import TargetOperator
from .spectral import spectral_distance
from .graph_seed import select_seeds, influence_bound
from .gradient_matching import (estimate_clean_subspace, craft_clean_label_delta,
                                principal_angles_deg, _grad_vec)


class Attack:
    def __init__(self, cfg, graph, surrogate, train_set, device):
        self.cfg = cfg
        self.device = device
        self.graph = graph
        self.surrogate = surrogate
        self.train_set = train_set
        self.N = graph["N"]
        a = cfg.attack
        self.trigger_len = a.trigger_len
        self.pattern_len = a.pattern_len
        self.bef_len = a.bef_tgr_len
        self.operator = TargetOperator(a, a.pattern_len, device)
        self.trigger_mode = a.trigger_mode
        if self.trigger_mode not in ("aligned", "generator"):
            raise ValueError(f"unknown trigger_mode {self.trigger_mode}")

        # contribution 5: choose target variables S
        gs = a.graph_seed
        if gs.enabled:
            self.atk_vars = select_seeds(
                graph["A"], self.N, a.alpha_s, method=gs.method,
                layers=gs.propagation_layers, tau=gs.gumbel_tau,
                steps=gs.steps, device=device, seed=cfg.train.seed)
            self.infl_bound = influence_bound(graph["A"], gs.propagation_layers, gs.gumbel_tau)
        else:
            k = max(1, int(a.alpha_s * self.N))
            self.atk_vars = torch.arange(k, device=device)
            self.infl_bound = None
        self.S = self.atk_vars.numel()

        # contribution c: orthogonal-basis trigger generator over S's subgraph
        A_sub = graph["A"][self.atk_vars][:, self.atk_vars]
        self.gen = TriggerGenerator(
            self.S, self.bef_len, self.trigger_len, A_sub,
            delta_trigger=a.delta_trigger, hidden=cfg.attack.get("hidden_dim", 64),
            use_basis=a.orthogonal_basis.enabled, device=device, seed=cfg.train.seed
        ).to(device)
        self.gen_opt = torch.optim.Adam(self.gen.parameters(), lr=cfg.train.attack_lr)

    # ---- trigger application (shared by craft / train / eval) ----
    def _context_for(self, x):
        """Recent normalized history feeding the generator: last bef_len steps
        of the target variables, excluding the trigger slot."""
        ctx = x[:, self.atk_vars, -self.trigger_len - self.bef_len:-self.trigger_len]
        return ctx                                   # (B, S, bef_len)

    def make_trigger(self, x):
        """Return trigger (B, S, trigger_len). Real-time: uses only past data."""
        B = x.shape[0]
        if self.trigger_mode == "aligned":
            # The same alternating pattern on every variable: message passing
            # averages over variables, so in-phase triggers add up while the
            # generator's mixed signs largely cancel.
            t = torch.arange(self.trigger_len, device=x.device)
            pat = self.cfg.attack.delta_trigger * (1.0 - 2.0 * (t % 2))
            return pat.expand(B, self.S, self.trigger_len)
        ctx = self._context_for(x).reshape(B * self.S, self.bef_len)
        # generator works per-graph of S nodes; loop-free by batching graphs
        trig = torch.stack([self.gen(ctx[i * self.S:(i + 1) * self.S]) for i in range(B)], 0)
        return trig                                  # (B, S, trigger_len)

    def trigger_apply(self, x):
        """Add the trigger to the last trigger_len input steps of S, so the
        change to the real input is bounded by delta_trigger."""
        x = x.clone()
        trig = self.make_trigger(x)
        x[:, self.atk_vars, -self.trigger_len:] += trig
        return x

    # ---- contribution 2 + 4: train the generator ----
    def train_generator(self, loader, steps_epochs=1):
        a = self.cfg.attack
        self.surrogate.eval()
        self.gen.train()
        for _ in range(steps_epochs):
            for x, y, y_clean, _ in loader:
                x, y_clean = x.to(self.device), y_clean.to(self.device)
                self.gen_opt.zero_grad()
                x_trig = self.trigger_apply(x)
                pred = self.surrogate(x_trig)
                # functional target over the pattern span
                y_tgt = y_clean.clone()
                seg = y_clean[:, self.atk_vars, :self.pattern_len].transpose(1, 2)
                y_tgt[:, self.atk_vars, :self.pattern_len] = self.operator(seg).transpose(1, 2)
                loss_atk = F.mse_loss(pred[:, self.atk_vars, :self.pattern_len],
                                      y_tgt[:, self.atk_vars, :self.pattern_len])
                loss = loss_atk
                if a.spectral.enabled:
                    # Compare the whole context+trigger segment with the same
                    # clean segment. The PSD is normalized, so the PSD of the
                    # bare trigger (coeff * fixed basis vector) would not depend
                    # on coeff and would give the generator no gradient.
                    L = self.bef_len + self.trigger_len
                    dspec = spectral_distance(
                        x_trig[:, self.atk_vars, -L:], x[:, self.atk_vars, -L:],
                        n_fft=a.spectral.n_fft, metric=a.spectral.metric)
                    loss = loss + a.spectral.weight * dspec
                loss.backward()
                self.gen_opt.step()

    # ---- poison window selection ----
    def select_poison_windows(self, loader):
        n_poison = max(1, int(self.cfg.attack.alpha_t * len(self.train_set)))
        how = self.cfg.attack.poison_select
        if how == "random":
            g = torch.Generator().manual_seed(1000 + self.cfg.train.seed)
            return torch.randperm(len(self.train_set), generator=g)[:n_poison].tolist()
        if how != "error":
            raise ValueError(f"unknown poison_select {how}")
        # highest surrogate error first
        self.surrogate.eval()
        errs = []
        with torch.no_grad():
            for x, y, y_clean, idx in loader:
                x, y_clean = x.to(self.device), y_clean.to(self.device)
                e = (self.surrogate(x) - y_clean).abs().mean(dim=(1, 2))
                errs += zip(e.tolist(), idx.tolist())
        errs.sort(reverse=True)
        return [ii for _, ii in errs[:n_poison]]

    # ---- contributions 3 + b: write clean-label poison ----
    def inject_clean_label(self, params):
        """Poison the training set in place; return the poisoned window indices.

        Callers must use the returned list as the poison ground truth:
        re-running select_poison_windows afterwards ranks the modified inputs
        and picks different windows.
        """
        a = self.cfg.attack
        ds = self.train_set
        loader = DataLoader(ds, batch_size=self.cfg.train.batch_size, shuffle=False)

        P_clean = None
        if a.grad_orthogonal.enabled:
            P_clean = estimate_clean_subspace(
                self.surrogate, loader, params, a.grad_orthogonal.rank,
                self.device, max_batches=a.grad_orthogonal.probe_batches)

        windows = self.select_poison_windows(loader)
        gm = a.gradient_matching
        dirty = not gm.enabled

        for i0 in windows:
            i1 = i0 + ds.len_in
            x = ds.normalize(ds.series[:, i0:i1]).unsqueeze(0)
            y_clean = ds.normalize(ds.series[:, i1:i1 + ds.len_out]).unsqueeze(0)

            if dirty:
                # ablation: write the target into the labels and stamp the
                # trigger into the input (visible, dirty)
                with torch.no_grad():
                    y = y_clean.clone()
                    seg = y_clean[:, self.atk_vars, :self.pattern_len].transpose(1, 2)
                    y[:, self.atk_vars, :self.pattern_len] = self.operator(seg).transpose(1, 2)
                    ds.window_labels[i0] = ds.denormalize(y).squeeze(0)
                    delta = self.trigger_apply(x) - x
            else:
                # clean-label: craft delta by gradient matching
                delta = craft_clean_label_delta(
                    self.surrogate, x, y_clean, self.trigger_apply, self.operator,
                    self.atk_vars, self.pattern_len, a.delta_input, params,
                    P_clean=P_clean, rho=a.grad_orthogonal.rho,
                    steps=gm.steps, lr=gm.lr, restarts=gm.get("restarts", 1),
                    device=self.device)
            ds.window_delta[i0] = delta.squeeze(0) * ds.std      # back to raw units

        return windows

    # ---- central quantity: Condition 1 (principal angles) ----
    def measure_condition1(self, params, rank=None, max_windows=16):
        """Principal angles between the backdoor subspace and the detector subspace.

        Backdoor (victim-informative) subspace U_atk: top-r directions of the
        attack-loss gradient -- what the victim must learn to install the door.
        Detector subspace P_clean: top-r clean-gradient directions a spectral-
        signature defense inspects. A LARGE minimum principal angle means the
        backdoor lives away from the detector -> simultaneously learnable and
        stealthy (Condition 1 feasible). Returns angles in degrees.
        """
        a = self.cfg.attack
        rank = rank or a.grad_orthogonal.rank
        ds = self.train_set
        self.surrogate.eval()

        n_usable = ds.T - ds.len_in - ds.len_out
        starts = list(range(0, max(1, n_usable), ds.len_in))[:max_windows]
        G = []
        for i0 in starts:
            i1 = i0 + ds.len_in
            x = ds.normalize(ds.series[:, i0:i1]).unsqueeze(0)
            y_clean = ds.normalize(ds.series[:, i1:i1 + ds.len_out]).unsqueeze(0)
            x_trig = self.trigger_apply(x)
            y_tgt = y_clean.clone()
            seg = y_clean[:, self.atk_vars, :self.pattern_len].transpose(1, 2)
            y_tgt[:, self.atk_vars, :self.pattern_len] = self.operator(seg).transpose(1, 2)
            pred = self.surrogate(x_trig)
            loss = F.mse_loss(pred[:, self.atk_vars, :self.pattern_len],
                              y_tgt[:, self.atk_vars, :self.pattern_len])
            G.append(_grad_vec(loss, params, create_graph=False).detach())
        G = torch.stack(G, 0)
        G = G - G.mean(0, keepdim=True)
        rank = min(rank, G.shape[0] - 1, G.shape[1])
        _, _, Vh = torch.linalg.svd(G, full_matrices=False)
        U_atk = Vh[:rank].T                                  # (P, r) backdoor subspace

        loader = DataLoader(ds, batch_size=self.cfg.train.batch_size, shuffle=False)
        P_clean = estimate_clean_subspace(
            self.surrogate, loader, params, rank, self.device,
            max_batches=a.grad_orthogonal.probe_batches)

        angles = principal_angles_deg(U_atk, P_clean)
        return {"min_angle_deg": float(angles.min()),
                "mean_angle_deg": float(angles.mean()),
                "max_angle_deg": float(angles.max()), "rank": int(rank)}
