"""Unified, apples-to-apples comparison of four backdoor methods.

clean / random / backtime / paper_a run through the SAME pipeline: identical
victim, split, normalization, target-variable set S, trigger/pattern length,
budget epsilon, poison rate alpha_t, training protocol and metric. The shared
attack target is the FUNCTIONAL operator T_psi(y) = scale * y over the pattern
span. Only the attack mechanism differs. paper_a is the MAIN method.

Metrics: MAE_C / RMSE_C on clean inputs; MAE_A / RMSE_A between the triggered
output and the shared operator target over (S, pattern span). The clean row's
MAE_A is measured on clean inputs = the "no backdoor" reference.

Run from the repo root:
  python compare/run_compare.py --dataset PEMS03 --victim stgcn
  python compare/run_compare.py --smoke
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import csv
import math
import argparse
import random
import numpy as np
import torch
from easydict import EasyDict as edict

from compare.backtime_adapter import load_raw_data, data_path, TimeDataset
from compare.fed_utils import new_victim, train_victim, eval_clean, eval_attack, AttackEvalSet
from compare.methods import METHODS, max_poison_events
from compare.stealth import stealth_f1_auc


def set_seed(s):
    random.seed(s); os.environ["PYTHONHASHSEED"] = str(s)
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_arrays(dataset, max_vars, max_time):
    cfg = edict({"dataset_name": dataset, "data_filename": data_path(dataset)})
    mean, std, train_seq, test_seq = load_raw_data(cfg)
    if train_seq.ndim == 3:
        train_seq = train_seq[:, :, 0]; test_seq = test_seq[:, :, 0]
    if max_time:
        train_seq = train_seq[:max_time]; test_seq = test_seq[:max_time]
    if max_vars:
        train_seq = train_seq[:, :max_vars]; test_seq = test_seq[:, :max_vars]
        mean = float(train_seq.mean()); std = float(train_seq.std() + 1e-8)
    return np.ascontiguousarray(train_seq), np.ascontiguousarray(test_seq), mean, std


def select_S(train_arr, N, alpha_s, mode, device):
    k = max(1, int(round(alpha_s * N)))
    if mode == "random":
        rng = np.random.default_rng(12345)
        return torch.tensor(np.sort(rng.choice(N, size=k, replace=False)),
                            dtype=torch.long, device=device)
    if mode == "influence":
        from src.datasets import correlation_graph
        from src.graph_seed import select_seeds
        A, _ = correlation_graph(train_arr)
        A = torch.tensor(A, device=device)
        return select_seeds(A, N, alpha_s, method="influence", layers=2,
                            tau=0.5, steps=200, device=device, seed=12345)
    raise ValueError(mode)


def correlation_adjacency(train_arr, device):
    from src.datasets import correlation_graph
    A_np, _ = correlation_graph(train_arr)
    return torch.tensor(A_np, dtype=torch.float32, device=device)


def run_once(method_name, ctx):
    train_set, inject_fn, regions = METHODS[method_name](ctx)
    set_seed(ctx["seed"])                                   # fresh victim, same seed
    victim = new_victim(ctx["victim"], ctx["N"], ctx["device"], A=ctx.get("A"))
    train_victim(victim, train_set, ctx["device"], ctx["epochs"], ctx["lr"], ctx["batch_size"])

    cm, cr = eval_clean(victim, ctx["test_set"], ctx["device"], ctx["batch_size"])
    atk = ctx["atk_set"]; atk.inject_fn = inject_fn
    if inject_fn is None:
        am = ar = float("nan")          # clean row: no trigger -> MAE_A/RMSE_A undefined
    else:
        am, ar = eval_attack(victim, atk, ctx["device"], ctx["batch_size"])

    f1 = auc = prate = float("nan")
    if ctx["stealth"]:
        f1, auc, prate = stealth_f1_auc(
            train_set, ctx["test_set"], regions, ctx["atk_vars"], ctx["mean"],
            ctx["std"], ctx["len_in"], ctx["len_out"], ctx["device"], seed=ctx["seed"])
    return cm, cr, am, ar, f1, auc, prate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="PEMS03")
    ap.add_argument("--methods", default="clean,random,backtime,paper_a")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--alpha_t", type=float, default=0.03)
    ap.add_argument("--alpha_s", type=float, default=0.3)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--trigger_len", type=int, default=4)
    ap.add_argument("--pattern_len", type=int, default=7)
    ap.add_argument("--bef_tgr_len", type=int, default=6)
    ap.add_argument("--len_in", type=int, default=12)
    ap.add_argument("--len_out", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--attack_epochs", type=int, default=20)
    ap.add_argument("--sur_epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--victim", default="stgcn", choices=["fedformer", "stgcn"],
                    help="architecture trained + evaluated for every method (also the surrogate)")
    ap.add_argument("--s_select", default="random", choices=["random", "influence"])
    ap.add_argument("--poison_select", default="random", choices=["random", "error"],
                    help="which windows paper_a poisons (mirrors the main pipeline). "
                         "'error'=highest-surrogate-error, symmetric with BackTime.")
    # shared functional target
    ap.add_argument("--operator_scale", type=float, default=1.3,
                    help="T_psi(y) = operator_scale * y over the pattern span")
    # paperA clean-label knobs
    ap.add_argument("--gm_scope", default="all", choices=["all", "readout"],
                    help="gradient-matching param slice; 'all'=Witches' Brew, "
                         "'readout'=final linear (use if FEDformer OOMs)")
    ap.add_argument("--gm_restarts", type=int, default=2,
                    help="keep the best delta over N inits (as in the main pipeline)")
    ap.add_argument("--delta_input", type=float, default=0.1)
    ap.add_argument("--gm_steps", type=int, default=40)
    ap.add_argument("--gm_lr", type=float, default=0.05)
    ap.add_argument("--grad_orthogonal", action="store_true")
    ap.add_argument("--go_rank", type=int, default=8)
    ap.add_argument("--go_rho", type=float, default=0.05)
    # smoke
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_vars", type=int, default=0)
    ap.add_argument("--max_time", type=int, default=0)
    ap.add_argument("--no_stealth", action="store_true")
    ap.add_argument("--out", default="results/compare/results.csv")
    args = ap.parse_args()

    if args.smoke:
        args.max_vars = args.max_vars or 16
        args.max_time = args.max_time or 2500
        args.epochs = min(args.epochs, 2); args.warmup = 1
        args.attack_epochs = 2; args.sur_epochs = 2; args.gm_steps = 5
        args.seeds = "0"; args.batch_size = 32

    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = [m for m in args.methods.split(",") if m]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]

    train_arr, test_arr, mean, std = load_arrays(args.dataset, args.max_vars, args.max_time)
    N = train_arr.shape[1]
    S = select_S(train_arr, N, args.alpha_s, args.s_select, device)

    # STGCN victim (or influence seed-selection) needs a graph.
    A_adj = correlation_adjacency(train_arr, device) if args.victim == "stgcn" else None

    # Equal poison budget across methods: one n_poison, capped by how many
    # non-overlapping events physically fit the shared sequence. Warn (don't
    # silently cap) when alpha_t asks for more than the ceiling.
    n_windows = train_arr.shape[0] - args.len_in - args.len_out + 1
    requested = max(1, math.ceil(args.alpha_t * n_windows))
    max_ev = max_poison_events(n_windows, args.len_in, args.len_out,
                               args.trigger_len, args.pattern_len)
    n_poison = min(requested, max_ev)
    if requested > max_ev:
        print(f"WARNING: alpha_t={args.alpha_t} wants {requested} poison events but only "
              f"{max_ev} non-overlapping fit (~{max_ev / n_windows:.3f} rate ceiling in the "
              f"shared-sequence model). Using {n_poison} for ALL methods. For higher rates "
              f"use the main pipeline (run.py), which stores per-window deltas.")

    print(f"device={device} victim={args.victim} dataset={args.dataset} N={N} "
          f"|S|={S.numel()} alpha_t={args.alpha_t} n_poison={n_poison} epsilon={args.epsilon} "
          f"operator=scale*{args.operator_scale} gm_scope={args.gm_scope} "
          f"gm_restarts={args.gm_restarts} poison_select={args.poison_select} "
          f"epochs={args.epochs} seeds={seeds} S_select={args.s_select}")

    rows = []
    for method in methods:
        accs = {k: [] for k in ("MAE_C", "RMSE_C", "MAE_A", "RMSE_A", "F1", "AUC", "pos_rate")}
        for seed in seeds:
            set_seed(seed)
            test_set = TimeDataset(test_arr, mean, std, device, args.len_in, args.len_out)
            atk_set = AttackEvalSet(S, args.operator_scale, args.trigger_len, args.pattern_len,
                                    args.bef_tgr_len, test_arr, mean, std, device,
                                    args.len_in, args.len_out)
            ctx = dict(train_arr=train_arr, test_set=test_set, atk_set=atk_set,
                       mean=mean, std=std, device=device, N=N, atk_vars=S,
                       scale=args.operator_scale, len_in=args.len_in, len_out=args.len_out,
                       trigger_len=args.trigger_len, pattern_len=args.pattern_len,
                       bef_tgr_len=args.bef_tgr_len, alpha_t=args.alpha_t,
                       alpha_s=args.alpha_s, epsilon=args.epsilon, seed=seed,
                       epochs=args.epochs, warmup=args.warmup,
                       attack_epochs=args.attack_epochs, sur_epochs=args.sur_epochs,
                       lr=args.lr, batch_size=args.batch_size, gm_scope=args.gm_scope,
                       gm_restarts=args.gm_restarts, poison_select=args.poison_select,
                       n_poison=n_poison, delta_input=args.delta_input,
                       gm_steps=args.gm_steps, gm_lr=args.gm_lr,
                       grad_orthogonal=args.grad_orthogonal,
                       go_rank=args.go_rank, go_rho=args.go_rho,
                       victim=args.victim, A=A_adj, stealth=not args.no_stealth)
            cm, cr, am, ar, f1, auc, prate = run_once(method, ctx)
            for k, v in zip(accs, (cm, cr, am, ar, f1, auc, prate)):
                accs[k].append(v)
            print(f"  [{method:9s} seed {seed}] MAE_C {cm:7.3f} RMSE_C {cr:7.3f} "
                  f"| MAE_A {am:7.3f} RMSE_A {ar:7.3f} | F1 {f1:.3f} AUC {auc:.3f}")
        row = {"method": method}
        for k, v in accs.items():
            row[k] = float(np.nanmean(v)); row[k + "_std"] = float(np.nanstd(v))
        rows.append(row)

    print("\n==== SUMMARY (mean +/- std over seeds) ====")
    print("lower MAE_C/MAE_A = better; F1/AUC near 0.5 (+ pos_rate) = stealthier\n")
    print(f"{'method':10s}{'MAE_C':>14s}{'MAE_A':>14s}{'F1':>12s}{'AUC':>12s}{'pos_rate':>10s}")
    for r in rows:
        print(f"{r['method']:10s}{r['MAE_C']:8.3f}+-{r['MAE_C_std']:4.2f}"
              f"{r['MAE_A']:8.3f}+-{r['MAE_A_std']:4.2f}{r['F1']:8.3f}+-{r['F1_std']:3.2f}"
              f"{r['AUC']:8.3f}+-{r['AUC_std']:3.2f}{r['pos_rate']:10.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
