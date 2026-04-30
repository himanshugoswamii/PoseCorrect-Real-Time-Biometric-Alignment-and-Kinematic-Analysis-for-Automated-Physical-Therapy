"""Automated check for low-light preprocessing (paper next step: dim conditions)."""

import numpy as np

import pose_estimation as pe


def test_enhance_low_light_raises_mean_luminance():
    rng = np.random.default_rng(42)
    dark = (rng.random((240, 320, 3)) * 40).astype(np.uint8)
    out = pe.enhance_low_light(dark)
    assert out.shape == dark.shape
    assert out.dtype == np.uint8
    assert float(np.mean(out)) > float(np.mean(dark)) + 5.0
