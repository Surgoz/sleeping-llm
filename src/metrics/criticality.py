"""
Criticality Metrics for Neural Networks and In-Silico Disorders of Consciousness.

Pillar 3: Re-ignition Physics & Criticality.

Theoretical Foundation:
The Critical Brain Hypothesis (Beggs & Plenz 2003, Chialvo 2010, Tagliazucchi 2016) posits that
conscious, adaptive neural systems operate near a non-equilibrium phase transition ("the edge of chaos").
- Subcritical regime (sigma < 1.0): Perturbations rapidly decay; system is rigid, frozen, comatose.
- Critical regime (sigma == 1.0): Perturbations propagate with optimal dynamic range and maximal integration.
- Supercritical regime (sigma > 1.0): Perturbations amplify uncontrollably into epileptic seizure-like states.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


def compute_layer_branching_ratios(layer_norms: np.ndarray) -> np.ndarray:
    """
    Computes the layer-to-layer branching parameter sigma_l = ||Delta h_{l+1}|| / ||Delta h_l||.

    Args:
        layer_norms: 1D array of perturbation norms for each layer (shape: (num_layers,)).

    Returns:
        ratios: 1D array of branching ratios of length (num_layers - 1).
    """
    layer_norms = np.asarray(layer_norms, dtype=float)
    if len(layer_norms) < 2:
        return np.array([1.0])

    ratios = []
    for l in range(len(layer_norms) - 1):
        prev = layer_norms[l]
        curr = layer_norms[l + 1]
        if prev > 1e-7:
            ratios.append(curr / prev)
        else:
            ratios.append(1.0 if curr <= 1e-7 else 10.0)

    return np.array(ratios)


def compute_temporal_branching_ratio(binary_evoked_matrix: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Computes the classic Beggs & Plenz (2003) temporal branching ratio across timesteps:
    sigma(t) = A(t+1) / A(t), where A(t) is the count of active units/layers at time t.

    Args:
        binary_evoked_matrix: 2D binary matrix (layers x timesteps).

    Returns:
        mean_sigma: Average branching parameter across active timesteps.
        temporal_sigmas: Array of instantaneous branching ratios.
    """
    active_per_time = np.sum(binary_evoked_matrix, axis=0)
    sigmas = []

    for t in range(len(active_per_time) - 1):
        a_t = active_per_time[t]
        a_next = active_per_time[t + 1]
        if a_t > 0:
            sigmas.append(a_next / a_t)

    if len(sigmas) == 0:
        return 0.0, np.array([])

    mean_sigma = float(np.mean(sigmas))
    return mean_sigma, np.array(sigmas)


def compute_criticality_index(branching_ratios: np.ndarray) -> Tuple[float, float, float]:
    """
    Quantifies proximity to criticality and dynamical stability across layers.
    Returns:
        kappa: Distance of mean branching ratio from 1.0, in (0, 1].
        mean_sigma: The mean branching ratio.
        stability: Critical stability score exp(-10 * variance(sigma)) in (0, 1].
                   High stability (~ 1.0) indicates smooth critical propagation.
                   Low stability indicates shock/volatility at lesion boundaries.
    """
    branching_ratios = np.asarray(branching_ratios, dtype=float)
    if len(branching_ratios) == 0:
        return 0.0, 0.0, 0.0

    mean_sigma = float(np.mean(branching_ratios))
    var_sigma = float(np.var(branching_ratios))

    kappa = float(np.exp(-abs(mean_sigma - 1.0)))
    stability = float(np.exp(-10.0 * var_sigma))

    return kappa, mean_sigma, stability


def classify_dynamical_regime(branching_ratio: float, tolerance: float = 0.15) -> str:
    """
    Classifies the dynamical phase state of the network.

    Args:
        branching_ratio: The observed branching parameter sigma.
        tolerance: Symmetrical boundary around 1.0 for criticality (default: 0.15).

    Returns:
        Regime label: 'subcritical (frozen/coma)', 'critical (edge-of-chaos)', or 'supercritical (seizure)'.
    """
    if branching_ratio < (1.0 - tolerance):
        return "Subcritical (Frozen / Comatose Attractor)"
    elif branching_ratio > (1.0 + tolerance):
        return "Supercritical (Runaway / Seizure-like Attractor)"
    else:
        return "Critical (Edge of Chaos / Conscious Operating Point)"


def compute_participation_ratio(hidden_matrix: np.ndarray) -> float:
    """
    Computes the Participation Ratio (PR) of covariance eigenvalues.
    PR measures the effective dimensionality of neural representations:
        PR = (sum lambda_i)^2 / sum (lambda_i^2)
    High PR indicates rich, distributed, scale-free integration (criticality).
    Low PR indicates low-rank collapse into degenerate attractors (coma).
    """
    if hidden_matrix.ndim != 2:
        hidden_matrix = hidden_matrix.reshape(hidden_matrix.shape[0], -1)

    centered = hidden_matrix - np.mean(hidden_matrix, axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)

    try:
        eigenvals = np.linalg.eigvalsh(cov)
        eigenvals = eigenvals[eigenvals > 1e-10]
        if len(eigenvals) == 0:
            return 1.0
        sum_e = np.sum(eigenvals)
        sum_sq = np.sum(eigenvals ** 2)
        pr = (sum_e ** 2) / sum_sq
        return float(pr)
    except np.linalg.LinAlgError:
        return 1.0


# ---------------------------------------------------------------------------
# Susceptibility and avalanche statistics (added 2026-11-25)
# ---------------------------------------------------------------------------

def compute_susceptibility(activity_fraction: np.ndarray, n_units: int) -> float:
    """
    Susceptibility chi = N * (<rho^2> - <rho>^2) of the fraction of active units rho(t)
    (e.g. Fosque et al., 2021, PRL 126:098101). Peaks near a critical point in models
    of neural activity; here it is only a descriptive statistic of the activity raster.
    """
    rho = np.asarray(activity_fraction, dtype=float)
    if rho.size < 2:
        return 0.0
    return float(n_units * (np.mean(rho ** 2) - np.mean(rho) ** 2))


def avalanche_sizes(binary_raster: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Avalanches along `axis` of a binary raster: maximal runs of consecutive slices with
    at least one active cell, bounded by silent slices. Size = active cells in the run.
    For a perturbation raster (layers x tokens) with axis=0, an avalanche is a run of
    consecutive layers carrying significant response.
    """
    raster = np.moveaxis(np.asarray(binary_raster) > 0, axis, 0)
    counts = raster.reshape(raster.shape[0], -1).sum(1)
    sizes, current = [], 0
    for c in counts:
        if c > 0:
            current += int(c)
        elif current > 0:
            sizes.append(current)
            current = 0
    if current > 0:
        sizes.append(current)
    return np.array(sizes, dtype=int)


def fit_avalanche_power_law(sizes: np.ndarray, s_min: int = 1) -> Dict[str, Any]:
    """
    Discrete power-law exponent by the continuous approximation of the MLE
    (Clauset, Shalizi & Newman, 2009): tau = 1 + n / sum(ln(s / (s_min - 0.5))), and the
    log-likelihood ratio R against an exponential fit on the same tail (R > 0 favours the
    power law; with sizes bounded by the raster size, neither fit is strong evidence).
    The approximation is biased for small s_min (reliable for s_min >= ~6).
    """
    s = np.asarray(sizes, dtype=float)
    s = s[s >= s_min]
    n = s.size
    if n < 10 or np.all(s == s[0]):
        return {"tau": float("nan"), "n_avalanches": int(n), "loglik_ratio_vs_exponential": float("nan"),
                "note": "too few or degenerate avalanches"}
    tau = 1.0 + n / np.sum(np.log(s / (s_min - 0.5)))
    ll_pl = np.sum(np.log(tau - 1) - np.log(s_min - 0.5) - tau * np.log(s / (s_min - 0.5)))
    lam = 1.0 / max(np.mean(s - s_min), 1e-9)
    ll_exp = np.sum(np.log(lam) - lam * (s - s_min))
    return {"tau": float(tau), "n_avalanches": int(n), "mean_size": float(np.mean(s)),
            "max_size": float(np.max(s)), "loglik_ratio_vs_exponential": float(ll_pl - ll_exp)}


def discrimination_auc(reference: np.ndarray, test: np.ndarray) -> float:
    """
    Probability that a random `test` value exceeds a random `reference` value (ties = 0.5).
    0.5 means the metric does not separate the two conditions; < 0.5 means it moves down.
    Returns NaN if any value is non-finite (e.g. an fp16 overflow): comparisons with NaN are all
    False, which would otherwise read as a spurious AUC of 0.
    """
    a = np.asarray(reference, dtype=float)[:, None]
    b = np.asarray(test, dtype=float)[None, :]
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    return float(np.mean((b > a) + 0.5 * (b == a)))
