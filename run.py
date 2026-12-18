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
"""
import argparse
import copy
import torch

from src.utils import load_config, apply_smoke, set_seed, resolve_device
from src.datasets import build_datasets
from src.victims import build_model
from src.attack import Attack
from src.train_victim import train_model, evaluate_clean
from src.evaluate import attack_success, crosstalk_matrix, crosstalk_summary
from src.defenses import spectral_signature_scores, fine_prune, motif_scores
from torch.utils.data import DataLoader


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
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg.smoke.enabled = True
    cfg = apply_smoke(cfg)
    cfg = apply_overrides(cfg, args.overrides)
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
    params = list(surrogate.readout.parameters())      # gradient-matching param slice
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

    if cfg.eval.report_crosstalk:
        # Reported for bases ON *and* OFF so ablation 6 can show the off-diagonal
        # filling in when the orthogonal bases are removed (shared trigger).
        C = crosstalk_matrix(victim, atk, eval_set, cfg, device)
        Cb = crosstalk_matrix(baseline, atk, eval_set, cfg, device)
        print(f"cross-talk (orthogonal_basis={cfg.attack.orthogonal_basis.enabled}):",
              crosstalk_summary(C))
        print("cross-talk, clean-trained baseline:", crosstalk_summary(Cb))

    if cfg.eval.defenses.spectral_signature:
        ss = spectral_signature_scores(victim, sets["train"], poison_idx, cfg, device)
        print(f"spectral-signature defense: AUC {ss['auc']:.3f} F1 {ss['f1']:.3f} "
              f"(0.5 / low = evaded)")

    if cfg.eval.defenses.get("motif", False):
        ms = motif_scores(victim, sets["train"], poison_idx, cfg, device)
        print(f"motif/matrix-profile defense: AUC {ms['auc']:.3f} F1 {ms['f1']:.3f} "
              f"(0.5 / low = evaded; a fixed repeated pattern should be caught)")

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


if __name__ == "__main__":
    main()
