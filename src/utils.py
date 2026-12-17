"""Shared helpers: config loading, seeding, device, metrics."""
import os
import random
import numpy as np
import torch


class Cfg(dict):
    """Attribute-access dict so cfg.attack.alpha_t works, loaded from YAML.

    Nested dicts are wrapped in place (stored back), so writes through
    attribute access (cfg.smoke.enabled = True) persist to the same object.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for key, val in list(self.items()):
            if isinstance(val, dict) and not isinstance(val, Cfg):
                self[key] = Cfg(val)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v


def load_config(path):
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Cfg(raw)


def apply_smoke(cfg):
    """Shrink the problem so the whole pipeline runs in seconds on CPU.

    This is a correctness check, not an experiment. It never changes the
    method, only sizes.
    """
    if not cfg.get("smoke", {}).get("enabled", False):
        return cfg
    s = cfg.smoke
    cfg.train.epochs = s.epochs
    cfg.train.warmup = s.warmup
    cfg.attack.gradient_matching.steps = s.grad_match_steps
    cfg.attack.graph_seed.steps = s.seed_steps
    cfg.train.device = "cpu"
    cfg["_smoke_max_vars"] = s.max_vars
    cfg["_smoke_max_time"] = s.max_time
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def mae(pred, true):
    return torch.mean(torch.abs(pred - true)).item()


def rmse(pred, true):
    return torch.sqrt(torch.mean((pred - true) ** 2)).item()
