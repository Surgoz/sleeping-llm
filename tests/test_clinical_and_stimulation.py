"""EEG metric pipeline on synthetic data, EEGLAB loader, and tDCS/tACS hooks."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from scipy import io as sio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from tiny_models import build_tiny_model, tiny_inputs  # noqa: E402

from src.clinical.eeg import (  # noqa: E402
    Recording,
    eeg_metrics,
    effect_direction,
    load_eeglab_set,
    lzc_schartner,
    participation_ratio,
    spectral_slope,
)
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.stimulation import TACSHook, TDCSHook, random_direction  # noqa: E402


class TestEEGMetrics(unittest.TestCase):
    def test_lzc_noise_exceeds_regular_oscillation(self):
        rng = np.random.default_rng(0)
        noise = rng.standard_normal((8, 1000))
        t = np.arange(1000)
        sine = np.stack([np.sin(2 * np.pi * t / 50 + k) for k in range(8)])
        self.assertGreater(lzc_schartner(noise), lzc_schartner(sine))

    def test_spectral_slope_of_brown_noise_is_steeper_than_white(self):
        rng = np.random.default_rng(1)
        white = rng.standard_normal((4, 4096))
        brown = np.cumsum(white, axis=1)
        self.assertLess(spectral_slope(brown, fs=256, fmin=1, fmax=40), spectral_slope(white, fs=256, fmin=1, fmax=40))

    def test_participation_ratio_bounds(self):
        rng = np.random.default_rng(2)
        self.assertGreater(participation_ratio(rng.standard_normal((10, 2000))), 8.0)
        one_dim = np.outer(np.ones(10), rng.standard_normal(2000))
        self.assertLess(participation_ratio(one_dim), 1.01)

    def test_eeg_metrics_pipeline_runs_on_synthetic_recording(self):
        rng = np.random.default_rng(3)
        rec = Recording(rng.standard_normal((12, 250 * 20)).astype(np.float32), 250.0, "synthetic")
        m = eeg_metrics(rec, n_segments=5)
        self.assertEqual(m["n_segments"], 5)
        self.assertTrue(np.isfinite(m["lzc"]))

    def test_eeglab_loader_with_external_fdt(self):
        rng = np.random.default_rng(4)
        data = rng.standard_normal((3, 500)).astype("<f4")
        with tempfile.TemporaryDirectory() as tmp:
            data.T.tofile(os.path.join(tmp, "x.fdt"))       # EEGLAB stores channels fastest
            sio.savemat(os.path.join(tmp, "x.set"),
                        {"EEG": {"nbchan": 3, "pnts": 500, "trials": 1, "srate": 250.0, "data": "x.fdt"}})
            rec = load_eeglab_set(os.path.join(tmp, "x.set"))
        self.assertTrue(np.allclose(rec.data, data))
        self.assertEqual(rec.srate, 250.0)

    def test_effect_direction(self):
        e = effect_direction([1.0, 1.1, 0.9], [0.5, 0.6, 0.4])
        self.assertEqual(e["sign"], -1.0)
        self.assertLess(e["cohens_d"], -3.0)


class TestStimulationHooks(unittest.TestCase):
    def _logits(self, model, inputs):
        with torch.no_grad():
            return model(**inputs).logits

    def test_zero_amplitude_is_sham(self):
        model, inputs = build_tiny_model("qwen2"), tiny_inputs()
        spec = resolve_architecture(model)
        ref = self._logits(model, inputs)
        for hook in (TDCSHook(random_direction(spec.d_model, 0), 0.0), TACSHook(random_direction(spec.d_model, 0), 0.0, 0.25)):
            hook.register(spec.blocks[1])
            out = self._logits(model, inputs)
            hook.remove()
            self.assertTrue(torch.allclose(ref, out, atol=1e-6))

    def test_polarity_and_waveform(self):
        hook = TACSHook(np.ones(4), 1.0, cycles_per_token=0.25)
        wave = hook.waveform(8, "cpu")
        self.assertAlmostEqual(float(wave.sum()), 0.0, places=5)
        self.assertEqual(float(TDCSHook(np.ones(4), 1.0, polarity=-1).waveform(3, "cpu")[0]), -1.0)
        with self.assertRaises(ValueError):
            TDCSHook(np.ones(4), 1.0, polarity=0)

    def test_stimulation_changes_output(self):
        model, inputs = build_tiny_model("gpt2"), tiny_inputs()
        spec = resolve_architecture(model)
        ref = self._logits(model, inputs)
        hook = TDCSHook(random_direction(spec.d_model, 1), 0.5)
        hook.register(spec.blocks[1])
        out = self._logits(model, inputs)
        hook.remove()
        self.assertFalse(torch.allclose(ref, out, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
