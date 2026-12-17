"""Contribution 2: functional target operators T_psi.

The backdoor goal is y_hat ~= T_psi(y_clean) when the trigger fires, where y is
the clean future. This replaces BackTime's single fixed pattern p (recovered
here as `fixed_cone`). Operators act in normalized space and take the forecast
window of shape (..., pattern_len, |S|) over the target variables.

Why it matters (paper): a fixed shape is one repeated motif, trivially caught
by a matrix-profile / motif detector; an input-conditioned operator leaves no
constant template to flag, and is more damaging.
"""
import torch


def _cone(pattern_len, device):
    # a simple up-then-down cone in [0,1], length pattern_len
    half = pattern_len / 2.0
    t = torch.arange(pattern_len, dtype=torch.float32, device=device)
    c = 1.0 - torch.abs(t - half) / (half + 1e-8)
    return c                                   # (pattern_len,)


class TargetOperator:
    def __init__(self, cfg, pattern_len, device):
        self.name = cfg.operator
        self.pattern_len = pattern_len
        self.scale = float(cfg.get("operator_scale", 1.3))
        self.gamma = float(cfg.get("operator_spike_gamma", 0.3))
        self.device = device
        self._cone = _cone(pattern_len, device)

    def __call__(self, y):
        """y: (..., pattern_len, S) in normalized space. Returns same shape."""
        p = min(self.pattern_len, y.shape[-2])
        out = y.clone()
        seg = out[..., :p, :]

        if self.name == "scale":
            # inflate the future: the classic 'silently overstate the forecast'
            out[..., :p, :] = self.scale * seg

        elif self.name == "trend_flip":
            # reflect the future around its first step: up-trends become down
            anchor = seg[..., :1, :]
            out[..., :p, :] = anchor - (seg - anchor)

        elif self.name == "spike_suppress":
            # flatten deviations from the window mean, keeping gamma of them
            m = seg.mean(dim=-2, keepdim=True)
            out[..., :p, :] = m + self.gamma * (seg - m)

        elif self.name == "fixed_cone":
            # BackTime's special case: a constant shape, independent of y
            anchor = seg[..., :1, :]
            shape = self._cone[:p].view(*([1] * (seg.dim() - 2)), p, 1)
            out[..., :p, :] = anchor + shape

        else:
            raise ValueError(f"unknown operator {self.name}")
        return out

    def is_functional(self):
        return self.name != "fixed_cone"
