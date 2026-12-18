#!/usr/bin/env python
"""Run the comparison / ablation harness and persist results + provenance.

Every invocation writes to its OWN folder under <repo>/results/compare/, so no
run ever overwrites another and the results travel with the repo across machines
(commit results/ to git; the large data/checkpoints stay local and gitignored).

Reproducibility note: an identical seed does NOT guarantee identical numbers on
different GPUs / CUDA / cuDNN versions. The saved results.csv is the record of
truth -- preserve it, do not rely on re-deriving the same floats on machine B.

Usage (run from BackTime-main/):
  python compare/run_logged.py --tag a0.03 -- --dataset PEMS03 --seeds 42 \
      --epochs 100 --warmup 10 --sur_epochs 100 --gm_steps 80 --alpha_t 0.03

Everything after `--` is passed verbatim to compare/run_compare.py (do NOT pass
--out; this wrapper sets it). --tag is a short label folded into the folder name.
"""
import os
import sys
import json
import socket
import platform
import datetime
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BACKTIME = os.path.dirname(HERE)                  # BackTime-main/
ROOT = os.path.dirname(BACKTIME)                  # repo root (has results/, .git)


def _sh(*a):
    try:
        return subprocess.check_output(a, cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main():
    argv = sys.argv[1:]
    tag = "run"
    if "--tag" in argv:
        i = argv.index("--tag")
        tag = argv[i + 1]
        del argv[i:i + 2]
    if argv and argv[0] == "--":
        argv = argv[1:]
    if "--out" in argv:
        sys.exit("do not pass --out; run_logged.py assigns the output path")

    sha = _sh("git", "rev-parse", "--short", "HEAD") or "nogit"
    dirty = bool(_sh("git", "status", "--porcelain"))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname()
    name = f"{stamp}_{host}_{sha}{'-dirty' if dirty else ''}_{tag}"
    outdir = os.path.join(ROOT, "results", "compare", name)
    os.makedirs(outdir, exist_ok=True)

    import torch
    meta = {
        "tag": tag,
        "git_sha": sha,
        "git_dirty": dirty,
        "host": host,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "argv": argv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": (torch.cuda.get_device_name(0)
                   if torch.cuda.is_available() else "cpu"),
    }
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    out_csv = os.path.join(outdir, "results.csv")
    cmd = [sys.executable, "compare/run_compare.py", *argv, "--out", out_csv]
    env = dict(os.environ, PYTHONPATH=".")
    log_path = os.path.join(outdir, "run.log")

    print(f"[run_logged] -> {outdir}")
    print(f"[run_logged] cmd: {' '.join(cmd)}\n")
    with open(log_path, "w") as log:
        log.write("# cmd: " + " ".join(cmd) + "\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=BACKTIME, env=env,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = p.wait()
    print(f"\n[run_logged] saved -> {outdir} (exit {rc})")
    sys.exit(rc)


if __name__ == "__main__":
    main()
