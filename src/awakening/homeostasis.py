"""
Homeostatic norm regulators and zero-oracle correction baselines.

These hooks were previously spread across `src/coma/hooks.py` and experiment
scripts 10, 11 and 13. They are moved here verbatim (same arithmetic, same
defaults) so that experiments import a single implementation.

Scientific caveat (see docs and ~/sleeping-llm-revision/evaluacion.md): when a
regulator is registered on the same block as `ComaHook` (output * alpha), the
norm rescaling cancels alpha exactly. Recovery from a pure scalar lesion is
therefore expected by construction and is NOT evidence of autonomous recovery
from arbitrary lesions. Test regulators against lesions that change direction
(noise, norm-preserving scrambles, head ablation) before drawing conclusions.
"""

from typing import Dict, List, Tuple

import numpy as np
import torch


def _split_output(output_tensor):
    if isinstance(output_tensor, tuple):
        return output_tensor[0], output_tensor[1:]
    return output_tensor, None


def _join_output(hidden, rest):
    return (hidden,) + rest if rest is not None else hidden


def _block_input(input_tensor):
    return input_tensor[0] if isinstance(input_tensor, tuple) else input_tensor


class _ForwardHookMixin:
    """Common register/remove behaviour for forward hooks on a single module."""

    hook_handle = None

    def register(self, layer_module):
        self.hook_handle = layer_module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


def _rescale_to_target(out_f32: torch.Tensor, target_norm: torch.Tensor, eps: float) -> torch.Tensor:
    out_norm = torch.norm(out_f32, p=2, dim=-1, keepdim=True)
    scale = torch.where(out_norm > eps, target_norm / (out_norm + eps), torch.ones_like(out_norm))
    return out_f32 * scale


class BlindHomeostaticNormHook(_ForwardHookMixin):
    """
    Mechanism C: position-uniform internal norm regulator.
    Rescales block output so that ||h_out|| = ||h_in|| * growth_factor per token.
    """

    def __init__(self, growth_factor: float = 1.0, eps: float = 1e-6):
        self.growth_factor = growth_factor
        self.eps = eps
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_f32 = _block_input(input_tensor).float()
        target = torch.norm(in_f32, p=2, dim=-1, keepdim=True) * self.growth_factor
        regulated = _rescale_to_target(h_out.float(), target, self.eps).to(h_out.dtype)
        return _join_output(regulated, rest)


class CalibratedHomeostaticHook(_ForwardHookMixin):
    """
    Mechanism D: sink-aware regulator with two static scalars per layer
    (`g_sink` for pos=0, `g_tok` for pos>=1), measured on an intact model with
    `calibrate_layer_norm_ratios`. It therefore DOES use the healthy model once.
    """

    def __init__(self, g_sink: float = 1.0, g_tok: float = 1.0, eps: float = 1e-6):
        self.g_sink = g_sink
        self.g_tok = g_tok
        self.eps = eps
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_norm = torch.norm(_block_input(input_tensor).float(), p=2, dim=-1, keepdim=True)
        target = in_norm.clone()
        target[:, 0:1, :] *= self.g_sink
        if target.shape[1] > 1:
            target[:, 1:, :] *= self.g_tok
        regulated = _rescale_to_target(h_out.float(), target, self.eps).to(h_out.dtype)
        return _join_output(regulated, rest)


class AutonomousHomeostaticHook(_ForwardHookMixin):
    """
    Regulator from experiment 10 (moved verbatim).
    Semantic tokens follow the upstream growth rate `g_auto` read from a tracker
    filled during the same forward pass; outlier tokens (||h_in|| > 4 * median)
    keep their norm until the equilibration layer (round(0.875 * n_layers)),
    where they are set to median * g_auto.
    """

    def __init__(self, layer_idx: int, total_layers: int, upstream_tracker: dict, eps: float = 1e-6):
        self.layer_idx = layer_idx
        self.total_layers = total_layers
        self.upstream_tracker = upstream_tracker
        self.eps = eps
        self.hook_handle = None
        self.equilibration_layer = int(round(total_layers * 0.875))

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_norm = torch.norm(_block_input(input_tensor).float(), p=2, dim=-1, keepdim=True)
        g_auto = self.upstream_tracker.get("online_tok_growth", 1.12)

        if in_norm.shape[1] > 1:
            med_norm = torch.median(in_norm[:, 1:, :], dim=1, keepdim=True).values
            is_outlier = in_norm > (4.0 * med_norm)
        else:
            med_norm = in_norm
            is_outlier = torch.zeros_like(in_norm, dtype=torch.bool)

        if self.layer_idx == self.equilibration_layer and in_norm.shape[1] > 1:
            outlier_target = med_norm * g_auto
        else:
            outlier_target = in_norm
        target = torch.where(is_outlier, outlier_target, in_norm * g_auto)
        regulated = _rescale_to_target(h_out.float(), target, self.eps).to(h_out.dtype)
        return _join_output(regulated, rest)


class AdaptiveAutonomousHomeostaticHook(_ForwardHookMixin):
    """
    Regulator from experiment 11 (moved verbatim). Outliers (||h|| > factor * median)
    and pos=0 keep their input norm; other tokens follow `g_auto`.
    """

    def __init__(self, upstream_tracker: dict, outlier_factor: float = 3.5, eps: float = 1e-6):
        self.upstream_tracker = upstream_tracker
        self.outlier_factor = outlier_factor
        self.eps = eps
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_norm = torch.norm(_block_input(input_tensor).float(), p=2, dim=-1, keepdim=True)
        g_auto = self.upstream_tracker.get("online_tok_growth", 1.12)

        if in_norm.shape[1] > 1:
            med_norm = torch.median(in_norm[:, 1:, :], dim=1, keepdim=True).values
            is_outlier = (in_norm > (self.outlier_factor * med_norm)).clone()
            is_outlier[:, 0:1, :] = True
        else:
            is_outlier = torch.zeros_like(in_norm, dtype=torch.bool)

        target = torch.where(is_outlier, in_norm, in_norm * g_auto)
        regulated = _rescale_to_target(h_out.float(), target, self.eps).to(h_out.dtype)
        return _join_output(regulated, rest)


class AlternativeBaselineHook(_ForwardHookMixin):
    """
    Zero-oracle correction baselines from experiment 10 (moved verbatim):
      - 'unit_rmsnorm': rescale every token to RMS = 10
      - 'clipping_plus_blind': clip to [-5, 5], then match (capped) input norm
      - 'fixed_scalar_2x': multiply by 2
    """

    def __init__(self, mode: str = "unit_rmsnorm", eps: float = 1e-6):
        self.mode = mode
        self.eps = eps
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_f32 = _block_input(input_tensor).float()
        out_f32 = h_out.float()
        if self.mode == "unit_rmsnorm":
            rms = torch.sqrt(torch.mean(out_f32 ** 2, dim=-1, keepdim=True) + self.eps)
            modified = (out_f32 / rms) * 10.0
        elif self.mode == "clipping_plus_blind":
            clipped = torch.clamp(out_f32, min=-5.0, max=5.0)
            in_n = torch.clamp(torch.norm(in_f32, p=2, dim=-1, keepdim=True), max=150.0)
            out_n = torch.norm(clipped, p=2, dim=-1, keepdim=True).clamp(min=self.eps)
            modified = clipped * (in_n / out_n)
        elif self.mode == "fixed_scalar_2x":
            modified = out_f32 * 2.0
        else:
            modified = out_f32
        return _join_output(modified.to(h_out.dtype), rest)


class TunableBaselineHook(_ForwardHookMixin):
    """Grid-searchable baselines from experiment 11 (moved verbatim)."""

    def __init__(self, family: str, param: float, eps: float = 1e-6):
        self.family = family
        self.param = param
        self.eps = eps
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h_out, rest = _split_output(output_tensor)
        in_f32 = _block_input(input_tensor).float()
        out_f32 = h_out.float()
        if self.family == "rmsnorm_target":
            rms = torch.sqrt(torch.mean(out_f32 ** 2, dim=-1, keepdim=True) + self.eps)
            modified = (out_f32 / rms) * self.param
        elif self.family == "clip_and_rescale":
            clipped = torch.clamp(out_f32, min=-self.param, max=self.param)
            in_n = torch.clamp(torch.norm(in_f32, p=2, dim=-1, keepdim=True), max=self.param * 10.0)
            out_n = torch.norm(clipped, p=2, dim=-1, keepdim=True).clamp(min=self.eps)
            modified = clipped * (in_n / out_n)
        elif self.family == "fixed_gain":
            modified = out_f32 * self.param
        else:
            modified = out_f32
        return _join_output(modified.to(h_out.dtype), rest)


class InternalResidualBypassBridge:
    """
    Mechanism B: routes the (cached) output of a pre-lesion block into a
    post-lesion block: h_target = beta_damaged * h_target + beta_skip * h_source.
    """

    def __init__(self, beta_damaged: float = 1.0, beta_skip: float = 1.0):
        self.beta_damaged = beta_damaged
        self.beta_skip = beta_skip
        self.cached_source = None
        self.source_handle = None
        self.target_handle = None

    def _source_hook(self, module, inp, out):
        h, _ = _split_output(out)
        self.cached_source = h.detach().clone()

    def _target_hook(self, module, inp, out):
        if self.cached_source is None:
            return out
        h, rest = _split_output(out)
        bridged = self.beta_damaged * h.float() + self.beta_skip * self.cached_source.float().to(h.device)
        return _join_output(bridged.to(h.dtype), rest)

    def register(self, source_block, target_block):
        self.source_handle = source_block.register_forward_hook(self._source_hook)
        self.target_handle = target_block.register_forward_hook(self._target_hook)

    def remove(self):
        for name in ("source_handle", "target_handle"):
            handle = getattr(self, name)
            if handle is not None:
                handle.remove()
                setattr(self, name, None)
        self.cached_source = None


def attach_upstream_growth_estimator(
    blocks, obs_start: int, obs_end: int, sharpening: float = 1.0
) -> Tuple[dict, List]:
    """
    Read-only observers on blocks [obs_start, obs_end) that estimate the median
    per-layer norm growth of semantic tokens (pos>=1) during the forward pass.
    `tracker["online_tok_growth"]` = median(ratios) * sharpening.
    Experiment 11 used sharpening=1.0; experiments 10, 13-16 used 1.05.
    """
    tracker = {"ratios": [], "online_tok_growth": 1.12}
    handles = []
    for u_idx in range(obs_start, obs_end):
        def make_obs(idx):
            def obs_hook(mod, inp, out):
                hi = _block_input(inp).float()
                ho = (out[0] if isinstance(out, tuple) else out).float()
                if hi.shape[1] > 1:
                    ni = torch.norm(hi[:, 1:, :], p=2, dim=-1)
                    no = torch.norm(ho[:, 1:, :], p=2, dim=-1)
                    r = (no / ni.clamp(min=1e-6)).median().item()
                    if idx == obs_start:
                        tracker["ratios"] = [r]
                    else:
                        tracker["ratios"].append(r)
                    if idx == obs_end - 1 and len(tracker["ratios"]) > 0:
                        tracker["online_tok_growth"] = float(np.median(tracker["ratios"])) * sharpening
            return obs_hook
        handles.append(blocks[u_idx].register_forward_hook(make_obs(u_idx)))
    return tracker, handles


def calibrate_layer_norm_ratios(
    model,
    tokenizer,
    blocks,
    start_layer: int,
    end_layer: int,
    device: str = "cpu",
    calibration_sentence: str = "The quick brown fox jumps over the lazy dog in a sunny afternoon.",
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Measures natural output/input L2 norm ratios per layer on one sentence of the
    INTACT model: `g_sink` at pos=0 and mean `g_tok` at pos>=1.
    """
    calib_inp = tokenizer(calibration_sentence, return_tensors="pt").to(device)
    sink_ratios: Dict[int, float] = {}
    tok_ratios: Dict[int, float] = {}
    handles = []
    for l_idx in range(start_layer, end_layer):
        def make_cal(idx):
            def chook(mod, inp, out):
                ni = torch.norm(_block_input(inp).float(), p=2, dim=-1)
                no = torch.norm((out[0] if isinstance(out, tuple) else out).float(), p=2, dim=-1)
                sink_ratios[idx] = round((no[0, 0] / ni[0, 0]).item(), 5)
                tok_ratios[idx] = round((no[0, 1:] / ni[0, 1:]).mean().item(), 5)
            return chook
        handles.append(blocks[l_idx].register_forward_hook(make_cal(l_idx)))
    try:
        with torch.no_grad():
            model(**calib_inp)
    finally:
        for h in handles:
            h.remove()
    return sink_ratios, tok_ratios
