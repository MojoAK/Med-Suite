import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


def load_ecg_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    required = {"time_s", "signal"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}.")
    return df


def lowpass_filter(signal: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 15:
        return arr.copy()
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    nyquist = 0.5 * fs
    norm_cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
    b, a = butter(order, norm_cutoff, btype="low")
    return filtfilt(b, a, arr)


def estimate_bpm(signal: np.ndarray, time_s: np.ndarray) -> tuple[float, np.ndarray]:
    arr = np.asarray(signal, dtype=np.float64)
    t = np.asarray(time_s, dtype=np.float64)
    if arr.size < 2 or t.size != arr.size:
        return 0.0, np.array([], dtype=int)

    duration_s = float(t[-1] - t[0])
    if duration_s <= 0:
        return 0.0, np.array([], dtype=int)

    peak_height = float(np.max(arr)) * 0.5
    if peak_height <= 0:
        return 0.0, np.array([], dtype=int)

    peaks, _ = find_peaks(arr, height=peak_height, distance=50)
    bpm = (len(peaks) / duration_s) * 60.0
    return float(bpm), peaks


def evaluate_alarm(bpm: float, low_bpm: float = 50.0, high_bpm: float = 120.0) -> tuple[str, str]:
    if not np.isfinite(bpm) or bpm <= 0:
        return "NO_SIGNAL", "No valid heartbeats detected."
    if bpm < low_bpm:
        return "ALARM_LOW", f"BPM ({bpm:.1f}) below low threshold ({low_bpm:.1f})."
    if bpm > high_bpm:
        return "ALARM_HIGH", f"BPM ({bpm:.1f}) above high threshold ({high_bpm:.1f})."
    return "NORMAL", f"BPM ({bpm:.1f}) within [{low_bpm:.1f}, {high_bpm:.1f}]."