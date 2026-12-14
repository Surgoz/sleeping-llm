"""
Pillar 5: compare EEG and transformer activations through shared, established metrics.

There is no defensible mapping from EEG channels to residual-stream dimensions, so this
module does NOT align matrices element-wise. Instead it computes the same metrics on both
systems (channels x time for EEG; units x tokens for the model) and compares the DIRECTION
and SIZE of the change between a reference state (awake / intact) and an altered state
(sedated / lesioned):

- lzc_schartner: Lempel-Ziv complexity of spontaneous activity, binarising each channel's
  analytic-signal amplitude at its mean, normalised by a channel-wise shuffled surrogate
  (Schartner et al., 2015, PLoS ONE 10:e0133532; lower under propofol).
- spectral_slope: slope of log power vs log frequency (aperiodic component; steeper under
  propofol, Colombo et al., 2019, NeuroImage 189:631). For tokens, "frequency" is cycles per token.
- participation_ratio: effective dimensionality of the channel covariance.
- Phi_WMS on top PCs (src/metrics/integration.py).

Data: `load_eeglab_set` reads EEGLAB .set/.fdt with scipy (no MNE dependency).
Public dataset used here: Chennu et al. 2016 propofol sedation, 20 healthy volunteers,
CC BY 2.0 UK, doi:10.17863/CAM.68959. It is NOT a disorders-of-consciousness dataset; no
open high-density EEG dataset of UWS/MCS patients was found (see docs).
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy import io as sio
from scipy import signal

from src.metrics.integration import PCAProjector, phi_wms
from src.metrics.pci import lempel_ziv_76_fast as lempel_ziv_76


@dataclass(frozen=True)
class Recording:
    data: np.ndarray          # [channels, samples]
    srate: float
    label: str


def _load_eeglab_v73(path: str, label: str) -> Recording:
    """EEGLAB .set saved as MATLAB v7.3 (HDF5); requires h5py."""
    import h5py
    with h5py.File(path, "r") as f:
        e = f["EEG"]
        nbchan, pnts = int(e["nbchan"][()].ravel()[0]), int(e["pnts"][()].ravel()[0])
        trials = int(e["trials"][()].ravel()[0])
        srate = float(e["srate"][()].ravel()[0])
        raw = e["data"]
        if raw.dtype == np.uint16:                     # char array -> .fdt file name
            fdt = os.path.join(os.path.dirname(path), "".join(chr(c) for c in raw[()].ravel()))
            data = np.fromfile(fdt, dtype="<f4").reshape((nbchan, pnts * trials), order="F")
        else:
            data = np.asarray(raw[()], dtype=np.float32).T.reshape((nbchan, pnts * trials), order="F")
    return Recording(data=data, srate=srate, label=label or os.path.basename(path))


def load_eeglab_set(path: str, label: str = "") -> Recording:
    """Reads an EEGLAB .set file (data inline or in the companion .fdt), epochs concatenated."""
    try:
        mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError:                        # MATLAB v7.3 -> HDF5
        return _load_eeglab_v73(path, label)
    eeg = mat["EEG"] if "EEG" in mat else None
    fields = eeg if eeg is not None else type("S", (), {k: v for k, v in mat.items()})
    nbchan, pnts = int(fields.nbchan), int(fields.pnts)
    trials = int(getattr(fields, "trials", 1) or 1)
    raw = fields.data
    if isinstance(raw, str):
        fdt = os.path.join(os.path.dirname(path), raw)
        data = np.fromfile(fdt, dtype="<f4").reshape((nbchan, pnts * trials), order="F")
    else:
        data = np.asarray(raw, dtype=np.float32).reshape((nbchan, pnts * trials), order="F")
    return Recording(data=data, srate=float(fields.srate), label=label or os.path.basename(path))


def _binarise_amplitude(x: np.ndarray) -> np.ndarray:
    amp = np.abs(signal.hilbert(x - x.mean(axis=1, keepdims=True), axis=1))
    return (amp > amp.mean(axis=1, keepdims=True)).astype(np.uint8)


def lzc_schartner(x: np.ndarray, seed: int = 0) -> float:
    """Normalised Lempel-Ziv complexity of a [channels, time] segment (time-major concatenation)."""
    b = _binarise_amplitude(x)
    raw = lempel_ziv_76("".join(b.T.flatten().astype(str)))
    rng = np.random.default_rng(seed)
    shuffled = np.stack([rng.permutation(row) for row in b])
    ref = lempel_ziv_76("".join(shuffled.T.flatten().astype(str)))
    return float(raw / max(ref, 1))


def spectral_slope(x: np.ndarray, fs: float = 1.0, fmin: float = 0.0, fmax: float = None) -> float:
    """Slope of the channel-averaged log-log power spectrum (Welch) between fmin and fmax."""
    nper = min(x.shape[1], 256 if fs > 1 else x.shape[1])
    f, p = signal.welch(x, fs=fs, nperseg=nper, axis=1)
    p = p.mean(axis=0)
    fmax = fmax or f[-1]
    mask = (f > max(fmin, 0)) & (f <= fmax) & (p > 0)
    if mask.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log10(f[mask]), np.log10(p[mask]), 1)[0])


def participation_ratio(x: np.ndarray) -> float:
    ev = np.clip(np.linalg.eigvalsh(np.cov(x)), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-30))


def segment(x: np.ndarray, length: int, n_max: int) -> List[np.ndarray]:
    starts = range(0, x.shape[1] - length + 1, length)
    return [x[:, s:s + length] for s in list(starts)[:n_max]]


def eeg_metrics(rec: Recording, seg_seconds: float = 2.0, n_segments: int = 30,
                band: Sequence[float] = (1.0, 40.0), phi_k: int = 6, lz_channels: int = 32,
                lz_decimate: int = 2) -> Dict[str, float]:
    """
    Median over segments of LZc and PR; spectral slope over the whole recording; Phi_WMS on PCs.
    LZc uses `lz_channels` evenly spaced channels after `lz_decimate`x decimation (cost control:
    the exact LZ76 parse of 91 ch x 500 samples takes minutes per segment in Python).
    """
    sos = signal.butter(4, band, btype="bandpass", fs=rec.srate, output="sos")
    x = signal.sosfiltfilt(sos, rec.data, axis=1)
    segs = segment(x, int(seg_seconds * rec.srate), n_segments)
    proj = PCAProjector(np.concatenate([s.T for s in segs]), k=phi_k)
    decimated = [signal.decimate(s, 4, axis=1).T for s in segs]   # Phi on 4x-decimated PCs
    lz_idx = np.linspace(0, x.shape[0] - 1, min(lz_channels, x.shape[0])).round().astype(int)
    lz_segs = [signal.decimate(s[lz_idx], lz_decimate, axis=1) if lz_decimate > 1 else s[lz_idx] for s in segs]
    return {
        "lzc": float(np.median([lzc_schartner(s, seed=i) for i, s in enumerate(lz_segs)])),
        "participation_ratio": float(np.median([participation_ratio(s) for s in segs])),
        "spectral_slope": spectral_slope(x, fs=rec.srate, fmin=band[0], fmax=band[1]),
        "phi_wms": phi_wms([proj(d) for d in decimated])["phi_wms"],
        "n_segments": len(segs),
    }


def activation_metrics(per_prompt_states: List[np.ndarray], projector: PCAProjector,
                       n_units: int = 64) -> Dict[str, float]:
    """
    Same metrics for transformer activations of one layer: units = top-`n_units` intact PCs
    (projector), time = tokens, one segment per prompt.
    """
    segs = [projector(s).T[:n_units] for s in per_prompt_states]       # [units, tokens]
    per_prompt = {
        "lzc": [lzc_schartner(s, seed=i) for i, s in enumerate(segs)],
        "participation_ratio": [participation_ratio(s) for s in segs],
        "spectral_slope": [spectral_slope(s) for s in segs],
    }
    out = {k: float(np.nanmedian(v)) for k, v in per_prompt.items()}
    out.update({"phi_wms": phi_wms([s[:6].T for s in segs])["phi_wms"], "n_segments": len(segs),
                "per_prompt": per_prompt})
    return out


def paired_effect(reference: Sequence[float], altered: Sequence[float]) -> Dict[str, float]:
    """Paired change (same subjects / same prompts): mean difference, d_z = mean(diff)/sd(diff), sign."""
    a, b = np.asarray(reference, float), np.asarray(altered, float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = b[ok] - a[ok]
    if diff.size < 2:
        return {"mean_change": float("nan"), "d_z": float("nan"), "sign": float("nan"), "n": int(diff.size)}
    sd = diff.std(ddof=1)
    return {"mean_change": float(diff.mean()), "d_z": float(diff.mean() / sd) if sd > 0 else float("nan"),
            "sign": float(np.sign(diff.mean())), "n": int(diff.size)}


def effect_direction(reference: Sequence[float], altered: Sequence[float]) -> Dict[str, float]:
    """Unpaired summary: mean change, standardised change (Cohen's d) and sign."""
    a, b = np.asarray(reference, float), np.asarray(altered, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"mean_change": float(np.mean(b) - np.mean(a)) if a.size and b.size else float("nan"),
                "cohens_d": float("nan"), "sign": float("nan")}
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    diff = float(b.mean() - a.mean())
    return {"mean_change": diff, "cohens_d": diff / pooled if pooled > 0 else float("nan"),
            "sign": float(np.sign(diff))}
