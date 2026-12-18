"""Ablation 5 curve: controllable downstream variables vs seed fraction.

For a grid of seed fractions alpha_s, select the seed set S two ways -- Paper A's
graph-influence maximization and random -- and count how many variables each
controls through message passing (`graph_seed.reach`). Writes a CSV; plotting
alpha_s against reach shows influence selection controls more variables per unit
of seed mass than random (the "controllable-variable curve" the plan asks for).

Run:
  python scripts/reach_curve.py --config configs/paperA.yaml --seed 42
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, set_seed, resolve_device
from src.datasets import build_datasets
from src.graph_seed import select_seeds, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paperA.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--f", type=float, default=0.5,
                    help="reach threshold = f * mean seed influence")
    ap.add_argument("--layers", type=int, default=None,
                    help="message-passing depth (default: config graph_seed.propagation_layers)")
    ap.add_argument("--grid", default="0.05,0.1,0.15,0.2,0.3,0.4,0.5")
    ap.add_argument("--out", default="results/compare/reach_curve.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = resolve_device(cfg.train.device)
    _, graph = build_datasets(cfg, device)
    A, N = graph["A"], graph["N"]
    gs = cfg.attack.graph_seed
    layers = args.layers or gs.propagation_layers
    grid = [float(x) for x in args.grid.split(",")]

    print(f"N={N} layers={layers} f={args.f} seed={args.seed}")
    rows = []
    for a_s in grid:
        S_inf = select_seeds(A, N, a_s, method="influence", layers=layers,
                             tau=gs.gumbel_tau, steps=gs.steps,
                             device=device, seed=args.seed)
        S_rnd = select_seeds(A, N, a_s, method="random",
                             device=device, seed=args.seed)
        r_inf = reach(A, S_inf, layers, args.f)
        r_rnd = reach(A, S_rnd, layers, args.f)
        rows.append({"alpha_s": a_s, "k": int(S_inf.numel()),
                     "reach_influence": r_inf, "reach_random": r_rnd})
        print(f"alpha_s={a_s:.2f} k={S_inf.numel():3d} "
              f"reach: influence={r_inf:4d}  random={r_rnd:4d}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
