# Unified comparison: clean / random / BackTime / Paper A on FEDformer

This harness runs all four methods through **one** pipeline so the numbers are
comparable. The victim is **FEDformer** for every method. It lives inside
`BackTime-main/` and reuses both repos' real code (BackTime's `Attacker`/
`TgrGCN`, Paper A's `src/gradient_matching`), so each method is faithful to its
source.

## What is held identical (the fairness invariants)

Everything except the attack mechanism is shared, enforced by `run_compare.py`:

- **Victim**: FEDformer, same config, re-initialised from the **same seed** for
  every method (only the training data differs).
- **Data**: BackTime's loader + split (60/20/20) + scalar mean/std normalization.
- **Target variables `S`**: one fixed set, identical across methods (and across
  seeds by default). `--s_select influence` switches to Paper A's graph-seed
  selection (study it as a separate ablation, not in the headline table).
- **Target pattern `p`**: BackTime's `cone`, scaled by the train std, used as the
  **one** attack target for everybody — including Paper A's gradient matching —
  so `MAE_A` measures the same thing. (Paper A's functional operators are a
  *separate* contribution; mixing targets would make `MAE_A` incomparable.)
- **Budget**: same `trigger_len`, `pattern_len`, `bef_tgr_len`, `epsilon`
  (trigger amplitude, std units), and `alpha_t` (poison rate).
- **Poison positions**: the same non-overlapping timestamps for every attack
  (BackTime's error-ranked selection is used only inside its own column).
- **Training protocol**: same epochs / lr / batch size / optimizer, same metric.
- **Seeds**: `--seeds 0,1,2` → mean ± std (BackTime reported none).

## Metrics (BackTime's) — six, in three groups

- `MAE_C` / `RMSE_C` (natural task): clean-input forecasting error. Lower and
  close to `clean` = the attack keeps normal forecasting intact.
- `MAE_A` / `RMSE_A` (backdoor): triggered output vs the shared target
  `p + anchor`, over the target variables and the pattern span. Lower = stronger
  backdoor. The `clean` row is measured on clean inputs (no trigger) = the
  "no backdoor" reference, matching BackTime's table.
- `F1` / `AUC` (stealthiness, BackTime Table 4): a USAD-style autoencoder is
  trained on the clean test windows and scores the poisoned train windows; a
  window is labelled poison if it overlaps that method's modified region.
  **AUC ~ 0.5 = stealthy** (detector cannot separate poison from clean); it is
  prevalence-independent and the robust comparator. `F1` depends on the positive
  rate, so it is always reported with `pos_rate`. The `clean` row has no poison,
  so F1/AUC are NaN by design. This follows the paper's protocol but is not the
  exact GDN/USAD network — swap the detector in `stealth.py` for those numbers.
  `--no_stealth` skips this stage. For F1 at the paper's ~1-3% field prevalence,
  raise `max_windows` in `stealth.py` so negatives are not subsampled.

A method "wins" only when all three hold at once: `MAE_C` ~ clean, `MAE_A` low,
and `AUC` ~ 0.5.

## Run

```bash
cd BackTime-main

# correctness smoke (tiny, seconds on GPU)
PYTHONPATH=. python compare/run_compare.py --smoke

# real run, PEMS03, 3 seeds
PYTHONPATH=. python compare/run_compare.py --dataset PEMS03 --seeds 0,1,2 \
    --epochs 50 --alpha_t 0.03 --epsilon 0.2

# attack-frontier sweep (research-plan style): vary the poison rate
for a in 0.015 0.03 0.10 0.20; do
  PYTHONPATH=. python compare/run_compare.py --alpha_t $a --out compare/res_$a.csv
done
```

Results print a mean±std summary and are written to `--out` (default
`compare/results.csv`).

## Important knobs

| flag | meaning |
| --- | --- |
| `--alpha_t` | temporal poison rate (default 0.03 = BackTime's) |
| `--alpha_s` | spatial rate → `|S|` |
| `--epsilon` | trigger amplitude budget (std units) |
| `--s_select random\|influence` | shared `S` vs Paper A graph-seed `S` |
| `--sur_epochs` / `--gm_steps` / `--delta_input` | Paper A clean-label strength |
| `--grad_orthogonal` | enable Paper A's `P_clean` evasion (off by default) |
| `--max_vars` / `--max_time` | truncate for a cheap partial run |

## Notes / honest caveats

- **Clean-label needs budget.** At smoke sizes `paper_a` looks weak; that is
  expected. Give it a converged surrogate (`--sur_epochs`), more `--gm_steps`,
  and often a higher `--alpha_t` than the dirty-label methods. The fair way to
  show this is the attack-frontier sweep above, not a single point.
- **Paper A's target here is BackTime's `cone`**, not its functional operator,
  purely so `MAE_A` is comparable. To showcase contribution 2 (functional
  targets), run Paper A's own repo with its operators and report it separately —
  do not put that `MAE_A` in this table.
- A **dirty-label Paper A** column (to isolate the clean-label cost) can be added
  by writing the shared target into the labels instead of crafting `delta`; the
  hook is `method_paper_a` in `methods.py`.
- This harness fixes a latent bug in BackTime's `trainer.py` (the FEDformer
  `x_mark` was built with shape `(B, N, 4)` instead of `(B, T, 4)`, which
  crashes whenever `N != seq_len`). The fix lives in `fed_utils._fed_forward`;
  `trainer.py` itself is untouched (this harness does not use it).
- BackTime ships cached attacker checkpoints in `checkpoints/attacker_*.pth`.
  This harness ignores them (it trains the attacker fresh every run), but
  BackTime's own `run.py` auto-loads them — delete them before any seed sweep
  with the original script.
