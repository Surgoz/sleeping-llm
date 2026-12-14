"""
Spatiotemporal Perturbational Complexity Index (PCI_ST / Casali et al. 2013).
Implements the clinical gold-standard methodology:
1. True in-silico TMS impulse perturbation (evoked response differential: Delta H = H_pert - H_base).
2. Data-driven statistical thresholding based on pre-stimulus baseline noise floor (99th percentile).
3. 2D Spatiotemporal matrix representation (Channels/Layers x Timesteps).
4. Casali source entropy asymptotic Lempel-Ziv normalization with minimal significance floor.
"""

from typing import Tuple, Optional
import numpy as np


def lempel_ziv_76(binary_string: str) -> int:
    """
    Computes Lempel-Ziv 1976 (LZ76) complexity of a binary sequence.
    Counts the number of distinct patterns encountered.
    """
    n = len(binary_string)
    if n == 0:
        return 0

    c = 1
    l = 1
    i = 0
    k = 1
    k_max = 1

    while l + k <= n:
        if binary_string[i + k - 1] == binary_string[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1

    return c


def compute_evoked_response(
    baseline_trajectory: np.ndarray,
    perturbed_trajectory: np.ndarray
) -> np.ndarray:
    """
    Isolates the causal perturbational response (analogous to Transcranial Evoked Potentials - TEPs).
    Delta H = H_perturbed - H_baseline

    The baseline MUST be the unpulsed pass under the same interventions (PR #1); for
    transformer models use src.metrics.evoked.paired_evoked_response, which does this.
    Shape: (channels/layers, timesteps)
    """
    return perturbed_trajectory - baseline_trajectory


def binarize_spatiotemporal_response(
    evoked_matrix: np.ndarray,
    baseline_noise: Optional[np.ndarray] = None,
    significance_percentile: float = 99.0
) -> Tuple[np.ndarray, float]:
    """
    Binarizes the 2D evoked response matrix against an empirical statistical noise floor.
    In clinical Casali PCI, only responses statistically exceeding pre-stimulus noise are set to 1.

    Args:
        evoked_matrix: 2D array (channels x time) of evoked activity.
        baseline_noise: 2D array of pre-stimulus / unperturbed baseline noise.
        significance_percentile: Percentile threshold for statistical significance (default: 99.0%).

    Returns:
        binary_matrix: 2D binary matrix of significant evoked activations.
        threshold: The absolute threshold value used.
    """
    if baseline_noise is not None:
        threshold = float(np.percentile(np.abs(baseline_noise), significance_percentile))
    else:
        # Robust estimate: 3x median absolute deviation of the unperturbed signal
        threshold = float(np.median(np.abs(evoked_matrix)) + 3.0 * np.std(evoked_matrix))

    if threshold <= 1e-9:
        threshold = 1e-4

    binary_matrix = (np.abs(evoked_matrix) > threshold).astype(int)
    return binary_matrix, threshold


def compute_casali_pci(
    evoked_matrix: np.ndarray,
    baseline_noise: Optional[np.ndarray] = None,
    significance_percentile: float = 99.0,
    min_activation_rate: float = 0.015,
    clip: bool = True
) -> float:
    """
    Computes the authentic 2D Spatiotemporal Perturbational Complexity Index (PCI).

    Note: for short matrices the asymptotic normalisation c_max can be smaller than
    the observed LZ76 count, giving raw values > 1. With clip=True (legacy default)
    they are clipped to 1.0, which hides saturation; pass clip=False to report it.

    Args:
        evoked_matrix: 2D array of shape (num_channels/layers, num_timesteps).
        baseline_noise: Optional baseline noise matrix for statistical thresholding.
        significance_percentile: Statistical cutoff (default: 99th percentile).
        min_activation_rate: Minimum fraction of significant ones required to consider
                             an evoked response non-silent (default: 1.5%).

    Returns:
        pci: Normalized Perturbational Complexity Index in [0, 1].
    """
    channels, timesteps = evoked_matrix.shape
    total_length = channels * timesteps

    if total_length == 0:
        return 0.0

    # 1. Statistical binarization based on baseline noise floor
    binary_matrix, _ = binarize_spatiotemporal_response(
        evoked_matrix, baseline_noise, significance_percentile
    )

    p1 = float(np.mean(binary_matrix))
    p0 = 1.0 - p1

    # Casali clinical rule: if the perturbation fails to elicit statistically significant
    # activity above the noise floor (e.g., flatline or silent brain death), PCI is exactly 0.
    if p1 < min_activation_rate or p0 < min_activation_rate:
        return 0.0

    # 2. 2D Spatiotemporal traversal: preserve spatial structure across time
    # Column-wise raster (all channels at t before t+1)
    serialized_stream = "".join(binary_matrix.T.flatten().astype(str))

    # 3. Calculate empirical LZ76 complexity
    c = lempel_ziv_76(serialized_stream)

    # 4. Source entropy calculation
    shannon_entropy = -(p1 * np.log2(p1) + p0 * np.log2(p0))

    # Asymptotic maximal complexity bound according to Casali et al. (2013)
    c_max = (total_length * shannon_entropy) / np.log2(total_length)

    if c_max <= 0:
        return 0.0

    pci = c / c_max
    return float(np.clip(pci, 0.0, 1.0)) if clip else float(pci)


def compute_pci(
    activation_matrix: np.ndarray,
    baseline_noise: Optional[np.ndarray] = None,
    **kwargs
) -> float:
    """Legacy backward-compatibility alias redirecting to compute_casali_pci."""
    return compute_casali_pci(activation_matrix, baseline_noise=baseline_noise, **kwargs)


def lempel_ziv_76_fast(binary_string: str) -> int:
    """
    Same count as `lempel_ziv_76` (exhaustive LZ76 parsing), computed with C-level substring
    search plus binary search on the phrase length. Valid because reproducibility is monotone:
    if s[i:i+k] occurs in s[:i+k-1], then s[i:i+k-1] occurs in s[:i+k-2].
    """
    s = binary_string
    n = len(s)
    i, c = 0, 0
    while i < n:
        lo, hi = 0, n - i            # largest reproducible length in [lo, hi]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if s.find(s[i:i + mid], 0, i + mid - 1) != -1:   # bounded search, no copy of the prefix
                lo = mid
            else:
                hi = mid - 1
        c += 1
        i += lo + 1
    return c
