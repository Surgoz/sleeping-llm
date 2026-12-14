"""
Pillar 3: stochastic resonance as an awakening intervention (foundational whitepaper, section 4.2):
"is there an optimal frequency or amplitude of stochastic perturbation that shakes the network out
of its attractor?"

At the chosen blocks, Gaussian noise is added to the block output on every `every_k`-th token:
    h_t <- h_t + a * ||h_t|| / sqrt(d) * n_t,     n_t ~ N(0, I)
so `a` is the noise level relative to the token norm (as the 'noise' lesion), and `every_k` sets
the temporal frequency (1 = every token).

Noise source:
  'prng'       : at every forward pass the generator seed is `seed` plus a draw from torch's global
                 CPU generator. Noise is therefore fresh across passes, reproducible once the
                 caller seeds torch, and identical in the two passes of a paired evoked-response
                 measurement (src/metrics/evoked.py reseeds torch before each pass: common random
                 numbers, so the pulse response does not contain noise differences).
  'os_entropy' : the generator is reseeded at every forward pass from os.urandom, which the Linux
                 kernel fills from hardware entropy (interrupt timing, CPU RDSEED). This is the
                 architecture of Cloudflare's LavaRand (physical entropy seeding a generator) and
                 tests brain/theories/chaotic_entropy_and_lavarand.md. The seeds drawn are logged
                 in `seeds_used`, so the run can be replayed exactly with source='replay'.
  'replay'     : uses a given list of seeds, one per forward pass.
"""

import math
import os
from typing import List, Optional, Sequence

import torch

SOURCES = ("prng", "os_entropy", "replay")


class StochasticResonanceHook:
    def __init__(self, amplitude: float, every_k: int = 1, source: str = "prng", seed: int = 0,
                 replay_seeds: Optional[Sequence[int]] = None):
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if every_k < 1 or amplitude < 0:
            raise ValueError("every_k must be >= 1 and amplitude >= 0")
        if source == "replay" and not replay_seeds:
            raise ValueError("source='replay' needs replay_seeds")
        self.amplitude = amplitude
        self.every_k = every_k
        self.source = source
        self.seed = seed
        self.replay_seeds = list(replay_seeds or [])
        self.calls = 0
        self.seeds_used: List[int] = []
        self.hook_handle = None

    def _next_seed(self) -> int:
        if self.source == "prng":
            s = self.seed + int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        elif self.source == "os_entropy":
            s = int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1)
        else:
            s = self.replay_seeds[self.calls]
        self.calls += 1
        self.seeds_used.append(s)
        return s

    def __call__(self, module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if self.amplitude == 0.0:
            return out
        h = hidden.float()
        gen = torch.Generator(device=h.device).manual_seed(self._next_seed())
        noise = torch.randn(h.shape, generator=gen, device=h.device, dtype=torch.float32)
        on = (torch.arange(h.shape[1], device=h.device) % self.every_k == 0).float()[None, :, None]
        tok_norm = torch.norm(h, dim=-1, keepdim=True)
        noisy = (h + on * noise * (self.amplitude * tok_norm / math.sqrt(h.shape[-1]))).to(hidden.dtype)
        return (noisy,) + tuple(out[1:]) if isinstance(out, tuple) else noisy

    def register(self, module):
        self.hook_handle = module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
