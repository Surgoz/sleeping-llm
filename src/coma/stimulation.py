"""
Pillar 5: tDCS / tACS-like stimulation simulated as residual-stream perturbations.

These are computational analogies only. A "stimulation" adds, at chosen blocks, a vector
along a fixed unit direction u with amplitude expressed relative to the mean token norm of
that block's output (so the dose is comparable across models and layers):
  tDCS : h_t <- h_t + polarity * a * ||h||_mean * u                      (constant in time)
  tACS : h_t <- h_t + a * ||h||_mean * sin(2 pi f t + phase) * u          (t = token index,
                                                                           f = cycles/token)
  tFUS : h_t <- h_t + a * ||h||_mean * on(t) * u_k                         (focal and pulsed)
         u_k keeps only the k largest-magnitude components of u (renormalised): a spatially
         focal target, by analogy with focused ultrasound reaching a small deep region;
         on(t) = 1 for the first round(duty * period) tokens of every `period` tokens (pulsed).
Directions: 'random' (seeded Gaussian) or any supplied vector (e.g. intact-minus-lesioned).
"""

import math
from typing import Optional

import numpy as np
import torch


class _StimulationHook:
    def __init__(self, direction: np.ndarray, amplitude: float):
        u = np.asarray(direction, dtype=np.float32)
        self.unit = torch.tensor(u / max(np.linalg.norm(u), 1e-12))
        self.amplitude = amplitude
        self.hook_handle = None

    def waveform(self, n_tokens: int, device) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        h = hidden.float()
        scale = torch.norm(h, dim=-1).mean() * self.amplitude
        wave = self.waveform(h.shape[1], h.device)[None, :, None]
        stimulated = (h + scale * wave * self.unit.to(h.device)).to(hidden.dtype)
        return (stimulated,) + tuple(out[1:]) if isinstance(out, tuple) else stimulated

    def register(self, module):
        self.hook_handle = module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


class TDCSHook(_StimulationHook):
    def __init__(self, direction: np.ndarray, amplitude: float, polarity: int = 1):
        super().__init__(direction, amplitude)
        if polarity not in (-1, 1):
            raise ValueError("polarity must be +1 (anodal analogue) or -1 (cathodal analogue)")
        self.polarity = polarity

    def waveform(self, n_tokens: int, device) -> torch.Tensor:
        return torch.full((n_tokens,), float(self.polarity), device=device)


class TACSHook(_StimulationHook):
    def __init__(self, direction: np.ndarray, amplitude: float, cycles_per_token: float, phase: float = 0.0):
        super().__init__(direction, amplitude)
        self.frequency = cycles_per_token
        self.phase = phase

    def waveform(self, n_tokens: int, device) -> torch.Tensor:
        t = torch.arange(n_tokens, device=device, dtype=torch.float32)
        return torch.sin(2 * math.pi * self.frequency * t + self.phase)


class TFUSHook(_StimulationHook):
    def __init__(self, direction: np.ndarray, amplitude: float, k_focal: int, duty: float = 0.5, period: int = 4):
        u = np.asarray(direction, dtype=np.float32)
        if not 1 <= k_focal <= u.size:
            raise ValueError(f"k_focal must be in 1..{u.size}")
        if not 0.0 < duty <= 1.0 or period < 1:
            raise ValueError("duty must be in (0, 1] and period >= 1")
        focal = np.zeros_like(u)
        keep = np.argsort(-np.abs(u))[:k_focal]
        focal[keep] = u[keep]
        super().__init__(focal, amplitude)
        self.k_focal, self.duty, self.period = k_focal, duty, period

    def waveform(self, n_tokens: int, device) -> torch.Tensor:
        n_on = max(1, int(round(self.duty * self.period)))
        return ((torch.arange(n_tokens, device=device) % self.period) < n_on).float()


def random_direction(d_model: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(d_model).astype(np.float32)
