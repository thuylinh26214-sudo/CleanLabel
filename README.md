# Paper A implementation: clean-label, functional, spectrally-certified, graph-seeded backdoors on multivariate forecasting

This is a reimplementation of the BackTime codebase rewritten to implement the
**Paper A** method. BackTime (NeurIPS 2024) is the dirty-label, fixed-pattern,
Transformer-victim baseline this method is designed to beat; every Paper A
contribution is a delta away from it, and all are wired here end-to-end.

> Status: this is a complete, runnable research codebase, CPU-smoke-tested so
> the full pipeline executes and every ablation switch runs. It has **not** been
> trained to convergence or tuned, so the numbers a real run produces are not in
> here. Treat it as the implementation to run experiments with, not as results.

## What changed from BackTime

| Aspect | BackTime (baseline) | Paper A (this repo) |
| --- | --- | --- |
| Label access | Dirty-label: overwrites the training future | **Clean-label**: perturbs inputs only, labels untouched |
| Install mechanism | Direct attack loss on injected labels | **Gradient matching** (Witches' Brew / Sleeper Agent) |
| Target | One fixed pattern `p` | **Functional operator** `T_psi(y)` |
| Stealth | Sum-to-zero norm loss | **Spectral-certified** STFT PSD distance + bound |
| Detector evasion | None | **Gradient-orthogonal** `P_clean` projection |
| Trigger structure | Single shared GCN trigger | **Orthogonal trigger bases** per variable |
| Variable selection | Attacker-specified | **Graph-influence** seed selection |
| Victim | TimesNet / FEDformer / Autoformer | **STGNN** (message-passing) + a Transformer for transfer |

## Code-to-contribution map

- **Contribution 2 (functional targets):** `src/operators.py` (`scale`, `trend_flip`, `spike_suppress`, and `fixed_cone` = BackTime's special case).
- **Contribution 3 (clean-label):** `src/datasets.py` (per-window `window_delta`; labels are the true future) and `src/gradient_matching.py` (`craft_clean_label_delta`).
- **Contribution 4 (spectral stealth):** `src/spectral.py` (`spectral_distance`, `detectability_bound`).
- **Contribution b (gradient-orthogonal evasion):** `src/gradient_matching.py` (`estimate_clean_subspace` builds `P_clean`; the `rho` penalty in `craft_clean_label_delta`).
- **Contribution c (orthogonal trigger bases):** `src/orthogonal.py` and the `use_basis` path in `src/trigger_generator.py`; cross-talk matrix in `src/evaluate.py`.
- **Contribution 5 (graph-influence seeds):** `src/graph_seed.py` (`select_seeds`, `influence_bound`).
- **Shared orchestration:** `src/attack.py` wires all of the above; `run.py` is the end-to-end driver.

## Install

```bash
pip install -r requirements.txt
```

Point `data.root` in `configs/paperA.yaml` at your PEMS `.npz` folder, or drop
`PEMS03.npz` etc. under `./data/<name>/`. (The repo auto-resolves to a sibling
BackTime `data/` dir if present.)

## Run

```bash
python run.py --config configs/paperA.yaml                 # full run (needs a GPU to be practical)
python run.py --config configs/paperA.yaml --smoke         # fast CPU correctness check (toy sizes)
```

Ablation switches (each isolates one contribution, as the paper's ablation table requires):

```bash
# clean-label -> dirty-label (isolates contribution 3; measures the clean-label cost)
python run.py --config configs/paperA.yaml --set attack.gradient_matching.enabled=false

# gradient-orthogonal projection off (contribution b): spectral-signature AUC should rise
python run.py --config configs/paperA.yaml --set attack.grad_orthogonal.enabled=false

# orthogonal bases off (contribution c): cross-talk off-diagonal should fill in
python run.py --config configs/paperA.yaml --set attack.orthogonal_basis.enabled=false

# functional -> fixed pattern (contribution 2): a motif detector should now catch it
python run.py --config configs/paperA.yaml --set attack.operator=fixed_cone

# graph-influence -> random seed selection (contribution 5)
python run.py --config configs/paperA.yaml --set attack.graph_seed.method=random
```

## Metrics reported

- **Clean MAE / RMSE:** natural forecasting on clean inputs stays intact.
- **Attack MAE / RMSE:** fidelity of the triggered output to `T_psi(y_clean)` over the target variables and pattern span (lower = the backdoor reproduces the operator better). This is fidelity to an input-conditioned operator, not a template match to a fixed shape.
- **Backdoor gain:** attack MAE of a baseline victim trained on clean data (same seed) minus that of the poisoned victim. Attack MAE alone does not show a backdoor; only a clearly positive gain does.
- **Cross-talk summary:** diagonal dominance of the cross-talk matrix `C` (contribution c); higher = more independent per-variable control. Compare with the clean-trained baseline: an unpoisoned model is already strongly diagonal.
- **Spectral-signature AUC / F1:** detector performance against the known poison mask (near 0.5 / low = evaded; contribution b targets this).
- **Attack MAE after fine-pruning:** backdoor survival through the fine-pruning defense, reported against an equally pruned clean baseline.

## Known limitations (honest)

- Not trained to convergence here; no reported experimental numbers.
- Gradient matching operates on the readout-parameter gradient slice by default (cheapest informative slice); widen `params` in `run.py` for the full parameter vector at higher cost.
- The orthogonal basis is exactly orthogonal only when `|S| <= trigger_len`; beyond that, variables are assigned round-robin to the `trigger_len` orthogonal directions and `group_coherence` reports the achieved separation. This is the information-theoretic ceiling for a length-`trigger_len` trigger and is discussed in the paper.
- STGNN / Transformer victims here are compact stand-ins; swap in STGCN / Graph WaveNet / AGCRN implementations via `src/victims/` for the paper's headline victim set.
- Novelty of the method still needs confirming against recent literature before publication (see the research-plan doc).

## Provenance

Built on the structure of BackTime (Lin, Liu, Fu, Qiu, Tong; NeurIPS 2024,
arXiv:2410.02195). The method implemented here (clean-label gradient matching
with gradient-orthogonal evasion, functional operator targets, spectral-certified
stealth, orthogonal trigger bases, and graph-influence seed selection) is the
Paper A design, not BackTime.
