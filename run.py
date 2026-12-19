"""End-to-end Paper A pipeline.

  surrogate warm-up
    -> graph-influence seed selection (5)
    -> train trigger generator: functional target (2) + spectral stealth (4)
    -> clean-label poison via gradient matching (3) with P_clean projection (b)
    -> train a FRESH victim on the (input-)poisoned, clean-label data
    -> evaluate: clean MAE/RMSE, attack success vs T_psi(y), cross-talk (c),
       spectral-signature + fine-pruning defenses

Usage:
  python run.py --config configs/paperA.yaml
  python run.py --config configs/paperA.yaml --smoke        # fast CPU check
  python run.py --config configs/paperA.yaml --set attack.gradient_matching.enabled=false   # dirty-label ablation
  python run.py --config configs/paperA.yaml --tag abl1_fixed --set attack.operator=fixed_cone

Every run auto-saves to results/runs/<date>_<host>_<gitSHA>_<tag>/ with:
  run.log      full console transcript (no need for `| tee`)
  meta.json    provenance: config, --set overrides, git SHA, host, torch, device
  results.json the final metrics (clean/attack MAE+RMSE, gain, cross-talk, defenses)
Pass --tag to label the folder; --out <dir> to pick the folder explicitly.
"""
import argparse
import copy
import os
import sys
import json
import socket
import platform
import datetime
import subprocess
import torch

from src.utils import load_config, apply_smoke, set_seed, resolve_device
from src.datasets import build_datasets
from src.victims import build_model
from src.attack import Attack
from src.gradient_matching import select_gm_params
from src.train_victim import train_model, evaluate_clean
from src.evaluate import attack_success, crosstalk_matrix, crosstalk_summary
from src.defenses import (spectral_signature_scores, fine_prune, motif_scores,
                          activation_clustering_scores)
from torch.utils.data import DataLoader


_REPO = os.path.dirname(os.path.abspath(__file__))


def _git(*a):
    try:
        return subprocess.check_output(["git", *a], cwd=_REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


class _Tee:
    """Write every print() to the console AND the run.log, at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def _jsonable(o):
    if hasattr(o, "item"):          # numpy / torch scalar
        return o.item()
    if hasattr(o, "__float__"):
        return float(o)
    return str(o)


def apply_overrides(cfg, overrides):
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        cur = node.get(parts[-1])
        if isinstance(cur, bool):
            val = val.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            val = int(val)
        elif isinstance(cur, float):
            val = float(val)
        node[parts[-1]] = val
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paperA.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", nargs="*", dest="overrides")
    ap.add_argument("--tag", default=None,
                    help="short label folded into the run-folder name")
    ap.add_argument("--out", default=None,
                    help="explicit output dir (default: results/runs/<auto>)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg.smoke.enabled = True
    cfg = apply_smoke(cfg)
    cfg = apply_overrides(cfg, args.overrides)

    # --- auto-save: every run writes to its OWN folder, no run overwrites
    #     another, and the record travels with the repo (results/ is tracked).
    tag = args.tag or (f"{cfg.data.dataset}_{cfg.attack.operator}"
                       f"_cl{cfg.attack.gradient_matching.enabled}_s{cfg.train.seed}")
    if cfg.smoke.enabled:
        tag = "smoke_" + tag
    if args.out:
        run_dir = args.out
    else:
        # folder = experiment name only; full provenance (date, git sha, host)
        # is still recorded inside meta.json.
        run_dir = os.path.join(_REPO, "results", "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    _logf = open(os.path.join(run_dir, "run.log"), "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _logf)
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "tag": tag,
            "config": args.config,
            "overrides": args.overrides or [],
            "smoke": bool(cfg.smoke.enabled),
            "git_sha": _git("rev-parse", "--short", "HEAD") or "nogit",
            "git_dirty": bool(_git("status", "--porcelain")),
            "host": socket.gethostname(),
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_requested": cfg.train.device,
        }, f, indent=2)
    print(f"[run] saving to {run_dir}")

    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    print(f"device={device} dataset={cfg.data.dataset} operator={cfg.attack.operator} "
          f"clean_label={cfg.attack.gradient_matching.enabled}")

    sets, graph = build_datasets(cfg, device)
    N, li, lo = graph["N"], cfg.data.len_input, cfg.data.len_output
    print(f"N={N} windows(train)={len(sets['train'])}")

    # surrogate
    surrogate = build_model(cfg.surrogate.model, N, li, lo, graph["A"], cfg.surrogate).to(device)
    # Gradient matching only transfers if the surrogate's gradients resemble the
    # fresh victim's, so train the surrogate to full strength. An under-trained
    # (warmup-only) surrogate was a major cause of weak clean-label transfer.
    print("training surrogate to convergence...")
    sur_cfg = copy.deepcopy(cfg); sur_cfg["train"]["epochs"] = max(cfg.train.warmup, cfg.train.epochs)
    train_model(surrogate, sets["train"], sets["val"], sur_cfg, device, quiet=True)

    # attack
    atk = Attack(cfg, graph, surrogate, sets["train"], device)
    print(f"target vars |S|={atk.S} (alpha_s={cfg.attack.alpha_s}); "
          f"influence seed-fraction bound={atk.infl_bound}")

    if cfg.attack.trigger_mode == "generator":
        print("training trigger generator (functional target + spectral stealth)...")
        gen_loader = DataLoader(sets["train"], batch_size=cfg.train.batch_size, shuffle=True)
        atk.train_generator(gen_loader, steps_epochs=max(1, cfg.train.epochs // 4))

    print("injecting clean-label poison (gradient matching + P_clean projection)...")
    scope = cfg.attack.gradient_matching.get("param_scope", "all")
    params = select_gm_params(surrogate, scope)        # gradient-matching param slice
    print(f"gradient-matching param_scope={scope} "
          f"({sum(p.numel() for p in params)} params, "
          f"restarts={cfg.attack.gradient_matching.get('restarts', 1)})")
    clean_train = copy.copy(sets["train"])             # unpoisoned view for the baseline
    clean_train.window_delta, clean_train.window_labels = {}, {}
    poison_idx = atk.inject_clean_label(params)
    print(f"poisoned {len(poison_idx)} windows (alpha_t={cfg.attack.alpha_t})")

    # Train two fresh victims from the same seed: only the training data differs,
    # so the gap in attack MAE is what the poison achieved.
    def fresh_victim(train_set):
        set_seed(cfg.train.seed)
        model = build_model(cfg.victim.model, N, li, lo, graph["A"], cfg.victim).to(device)
        return train_model(model, train_set, sets["val"], cfg, device, quiet=True)

    print("training fresh victim on poisoned data...")
    victim = fresh_victim(sets["train"])
    print("training baseline victim on clean data...")
    baseline = fresh_victim(clean_train)

    # evaluation (tune on val; keep test for the final numbers)
    eval_set = sets[cfg.eval.split]
    cm, cr = evaluate_clean(victim, eval_set, cfg, device)
    am, ar = attack_success(victim, atk, eval_set, cfg, device)
    bcm, bcr = evaluate_clean(baseline, eval_set, cfg, device)
    bam, bar = attack_success(baseline, atk, eval_set, cfg, device)
    print(f"\n==== RESULTS ({cfg.eval.split}) ====")
    print(f"clean  MAE {cm:.4f} | RMSE {cr:.4f}   (clean-trained baseline: {bcm:.4f} | {bcr:.4f})")
    print(f"attack MAE {am:.4f} | RMSE {ar:.4f}   (clean-trained baseline: {bam:.4f} | {bar:.4f})")
    print(f"backdoor gain {bam - am:+.4f} attack MAE vs baseline "
          f"({100 * (bam - am) / bam:+.1f}%; <= 0 means no backdoor effect)")

    metrics = {
        "split": cfg.eval.split,
        "dataset": cfg.data.dataset,
        "operator": cfg.attack.operator,
        "clean_label": cfg.attack.gradient_matching.enabled,
        "seed": cfg.train.seed,
        "alpha_t": cfg.attack.alpha_t,
        "alpha_s": cfg.attack.alpha_s,
        "n_poison": len(poison_idx),
        "clean_mae": cm, "clean_rmse": cr,
        "clean_mae_baseline": bcm, "clean_rmse_baseline": bcr,
        "attack_mae": am, "attack_rmse": ar,
        "attack_mae_baseline": bam, "attack_rmse_baseline": bar,
        "backdoor_gain_mae": bam - am,
    }

    if cfg.eval.report_crosstalk:
        # Reported for bases ON *and* OFF so ablation 6 can show the off-diagonal
        # filling in when the orthogonal bases are removed (shared trigger).
        C = crosstalk_matrix(victim, atk, eval_set, cfg, device)
        Cb = crosstalk_matrix(baseline, atk, eval_set, cfg, device)
        print(f"cross-talk (orthogonal_basis={cfg.attack.orthogonal_basis.enabled}):",
              crosstalk_summary(C))
        print("cross-talk, clean-trained baseline:", crosstalk_summary(Cb))
        metrics["orthogonal_basis"] = cfg.attack.orthogonal_basis.enabled
        metrics["crosstalk"] = crosstalk_summary(C)
        metrics["crosstalk_baseline"] = crosstalk_summary(Cb)

    if cfg.eval.defenses.spectral_signature:
        ss = spectral_signature_scores(victim, sets["train"], poison_idx, cfg, device)
        print(f"spectral-signature defense: AUC {ss['auc']:.3f} F1 {ss['f1']:.3f} "
              f"(0.5 / low = evaded)")
        metrics["spectral_signature"] = ss

    if cfg.eval.defenses.get("motif", False):
        ms = motif_scores(victim, sets["train"], poison_idx, cfg, device)
        print(f"motif/matrix-profile defense: AUC {ms['auc']:.3f} F1 {ms['f1']:.3f} "
              f"(0.5 / low = evaded; a fixed repeated pattern should be caught)")
        metrics["motif"] = ms

    if cfg.eval.defenses.get("activation_clustering", False):
        ac = activation_clustering_scores(victim, sets["train"], poison_idx, cfg, device)
        print(f"activation-clustering defense: AUC {ac['auc']:.3f} F1 {ac['f1']:.3f} "
              f"(0.5 / low = evaded)")
        metrics["activation_clustering"] = ac

    if cfg.eval.defenses.fine_pruning:
        # prune the baseline too, so the extra tuning epoch is not mistaken
        # for backdoor strength
        set_seed(cfg.train.seed)
        vic2 = fine_prune(copy.deepcopy(victim), sets["train"], cfg, device)
        set_seed(cfg.train.seed)
        base2 = fine_prune(copy.deepcopy(baseline), clean_train, cfg, device)
        am2, _ = attack_success(vic2, atk, eval_set, cfg, device)
        bam2, _ = attack_success(base2, atk, eval_set, cfg, device)
        print(f"after fine-pruning: attack MAE {am2:.4f} (vs {am:.4f} before; "
              f"pruned baseline {bam2:.4f}); backdoor gain {bam2 - am2:+.4f}")
        metrics["attack_mae_pruned"] = am2
        metrics["attack_mae_baseline_pruned"] = bam2
        metrics["backdoor_gain_mae_pruned"] = bam2 - am2

    if cfg.eval.get("condition1", False):
        # Paper's central quantity: principal angles between the backdoor
        # (victim-informative) subspace and the spectral-signature detector
        # subspace. Larger min-angle = the two are separable = attack feasible.
        c1 = atk.measure_condition1(params)
        print(f"Condition 1 (principal angles deg): min {c1['min_angle_deg']:.1f} "
              f"mean {c1['mean_angle_deg']:.1f} max {c1['max_angle_deg']:.1f} "
              f"(rank {c1['rank']}; larger = more separable = more feasible/stealthy)")
        metrics["condition1"] = c1

    with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_jsonable)
    print(f"\n[run] results saved -> {run_dir}")
    sys.stdout = sys.__stdout__
    _logf.close()


if __name__ == "__main__":
    main()
