import numpy as np
import signal_utils


def test_flatline_no_crash():
    t = np.linspace(0, 10, 2500)
    zeros = np.zeros_like(t)
    bpm, peaks = signal_utils.estimate_bpm(zeros, t)
    status, _ = signal_utils.evaluate_alarm(bpm)
    assert len(peaks) == 0
    assert status == "NO_SIGNAL"


def test_nan_filtered_safely():
    sig = np.array([1.0, np.nan, 2.0, np.inf, 1.5] * 20)
    out = signal_utils.lowpass_filter(sig, fs=250.0, cutoff_hz=15.0)
    assert np.all(np.isfinite(out))