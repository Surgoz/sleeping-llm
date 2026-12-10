"""
Approximate integrated information over latent trajectories (Gaussian whole-minus-sum Phi).

Definition used here: the whole-minus-sum measure Phi_WMS analysed in Mediano, Seth &
Barrett (2019, Entropy 21:17), in the autoregressive Gaussian setting of Barrett & Seth
(2011, PLoS Comput Biol 7:e1001052):
  units  = the top-k principal components of one layer's residual stream (PCA fitted on the
           intact model, then applied unchanged to every condition);
  time   = token position; transitions (x_{t-1}, x_t) are pooled over prompts.
  I(X)   = I(X_{t-1}; X_t) under a Gaussian model
         = 0.5 * [log det Sigma(X_t) - log det Sigma(X_t | X_{t-1})]
  Phi(P) = I(X) - I(M1) - I(M2) for a bipartition P = {M1, M2} of the units
  MIB    = bipartition minimising Phi(P) / min(|M1|, |M2|)   (size normalisation)
  Phi_WMS = Phi(MIB). It can be NEGATIVE when redundancy between parts dominates;
  negative values are reported as they are, not clipped.

Caveats: this is ONE tractable approximation among several that disagree with each other
(Mediano et al., 2019, Entropy 21:17); it depends on the choice of units, layer, lag and
normalisation, and a high value is not evidence of consciousness. Mutual information is
invariant to invertible linear maps within each part, so a global rescaling of the
residual stream (e.g. residual damping) does not by itself change Phi_WMS.
"""

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _logdet(cov: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(cov)
    return float(value) if sign > 0 else float("-inf")


def _regularise(cov: np.ndarray, ridge: float) -> np.ndarray:
    scale = max(float(np.trace(cov)) / cov.shape[0], 1e-12)
    return cov + ridge * scale * np.eye(cov.shape[0])


def lagged_mutual_information(past: np.ndarray, now: np.ndarray, ridge: float = 1e-6) -> float:
    """Gaussian I(past; now) in nats. past, now: [n_samples, n_units]."""
    joint = np.cov(np.concatenate([now, past], axis=1), rowvar=False)
    joint = _regularise(np.atleast_2d(joint), ridge)
    n = now.shape[1]
    s_now, s_past, s_np = joint[:n, :n], joint[n:, n:], joint[:n, n:]
    conditional = s_now - s_np @ np.linalg.solve(s_past, s_np.T)
    return 0.5 * (_logdet(s_now) - _logdet(_regularise(conditional, ridge)))


def transitions(trajectories: Sequence[np.ndarray], lag: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    past = np.concatenate([t[:-lag] for t in trajectories if len(t) > lag])
    now = np.concatenate([t[lag:] for t in trajectories if len(t) > lag])
    return past, now


def phi_wms(trajectories: Sequence[np.ndarray], lag: int = 1, ridge: float = 1e-6) -> Dict[str, object]:
    """Whole-minus-sum Phi at the minimum information bipartition (exhaustive search)."""
    past, now = transitions(trajectories, lag)
    n_units = now.shape[1]
    whole = lagged_mutual_information(past, now, ridge)
    best = None
    for size in range(1, n_units // 2 + 1):
        for part in combinations(range(n_units), size):
            rest = [u for u in range(n_units) if u not in part]
            phi = whole - lagged_mutual_information(past[:, part], now[:, part], ridge) \
                - lagged_mutual_information(past[:, rest], now[:, rest], ridge)
            normalised = phi / min(len(part), len(rest))
            if best is None or normalised < best["normalised"]:
                best = {"phi": phi, "normalised": normalised, "partition": [list(part), rest]}
    return {"phi_wms": float(best["phi"]), "phi_normalised": float(best["normalised"]),
            "mib": best["partition"], "whole_mutual_information": float(whole),
            "n_transitions": int(now.shape[0]), "n_units": n_units}


class PCAProjector:
    """PCA fitted once (intact model) and applied to any condition."""

    def __init__(self, states: np.ndarray, k: int = 6):
        self.mean = states.mean(0)
        _, _, vt = np.linalg.svd(states - self.mean, full_matrices=False)
        self.components = vt[:k]

    def __call__(self, states: np.ndarray) -> np.ndarray:
        return (states - self.mean) @ self.components.T


def phi_wms_for_layer(per_prompt_states: List[np.ndarray], projector: PCAProjector,
                      lag: int = 1) -> Dict[str, object]:
    return phi_wms([projector(s) for s in per_prompt_states], lag=lag)
