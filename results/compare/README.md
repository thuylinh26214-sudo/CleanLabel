# Comparison / ablation runs (portable results)

Each run produced by `BackTime-main/compare/run_logged.py` lands in its own
folder here, named `<date>_<host>_<gitSHA>[-dirty]_<tag>/`, containing:

- `results.csv` — the mean±std table over seeds (the numbers).
- `meta.json`   — provenance: git SHA, host, date, full argv, python/torch/device.
- `run.log`     — full stdout of the run.

Nothing here is ever overwritten, so results accumulate safely across machines.

## Keeping results when moving between machines

These files are small text and **committed to git** — git is the sync channel.

- **Before running on a machine:** `git pull`
- **After a run:** `git add results/compare && git commit -m "..." && git push`

The large inputs (`*.npz` datasets, `*.pth` checkpoints) are gitignored and
**stay local** — place them once on each machine; they are not needed to keep or
read results, only to re-run.

## Caveat

An identical seed does not guarantee identical numbers on different GPU / CUDA /
cuDNN. `results.csv` is the record of truth; do not rely on re-deriving the same
floats elsewhere. `meta.json` records the exact code + device each number came from.
