# compare/ — unified 4-method comparison (lives in the main repo)

Apples-to-apples comparison of **clean / random / backtime / paper_a** (paper_a
is the main method). All four share the same victim, data split, normalization,
target-variable set S, trigger/pattern length, budget, poison rate, training
protocol and metric — only the attack mechanism differs.

**Shared attack target:** the functional operator `T_psi(y) = scale * y`
(operator *scale*, default 1.3) over the pattern span. Every method aims at this
same target, so `MAE_A` is comparable.

## Layout

| file | role |
|---|---|
| `backtime_adapter.py` | the ONLY bridge to `BackTime-main/`: re-exports `TimeDataset` / `load_raw_data` / `fft_compress`, a lazy FEDformer accessor, the operator helpers, and `OperatorAttacker` (BackTime's `Attacker` redirected to the operator target). |
| `fed_utils.py` | victim plumbing (FEDformer + STGCN), training/eval, `FedWrap`, `AttackEvalSet` with the operator target. |
| `methods.py` | the four methods, each returning `(poisoned_train, inject_fn, regions)`. |
| `stealth.py` | USAD-style F1 / ROC-AUC detector (self-contained). |
| `run_compare.py` | driver + CLI + CSV writer. |
| `run_logged.py` | wrapper that saves each run to `results/compare/<stamp>/`. |

`BackTime-main/` stays in the tree as the source of BackTime's own code (TgrGCN,
Attacker, FEDformer, data). This harness no longer lives inside it.

## Run (from the repo root)

```bash
# smoke (STGCN victim avoids FEDformer/matplotlib)
python compare/run_compare.py --smoke --victim stgcn

# real, logged (headline at alpha_t=0.03, matched to BackTime)
python compare/run_logged.py --tag a0.03 -- --dataset PEMS03 --victim stgcn \
    --seeds 0,1,2 --epochs 100 --warmup 10 --sur_epochs 100 --gm_steps 80 \
    --alpha_t 0.03 --operator_scale 1.3
```

Metrics: `MAE_C` (clean-input error, lower better), `MAE_A` (distance to the
operator target over S × pattern span, lower = attack works), `F1` / `AUC`
(detector; near 0.5 + `pos_rate` = stealthy). `--gm_scope all` is full
Witches' Brew; drop to `readout` if the FEDformer victim runs out of memory.
