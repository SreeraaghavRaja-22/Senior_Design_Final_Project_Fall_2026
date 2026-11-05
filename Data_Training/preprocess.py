"""PulsePrint - shared PPG preprocessing for training (Mac) and inference (Pi).

Both sides import this file, so a window is turned into features the same way
everywhere. Input is the raw ADC trace from the ESP32 at 200 Hz.

    from preprocess import load_take, take_windows, window_features, FEATURES
"""
import math

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 200                 # samples per second
BAND_HZ = (0.5, 5.0)     # heart-rate band (30-300 bpm)
WINDOW_S = 3.0           # length of one window fed to the model
STEP_S = 1.0             # windows start every second (2 s overlap)
HR_RANGE_BPM = (40, 180) # where to look for the pulse rhythm
ADC_MAX = 4095

# Model inputs, in order. Heart rate and DC level are left out on purpose:
# heart rate is meaningless for a spoof, and the DC level mostly reflects the
# front-end's offset, which would change if the hardware changes.
FEATURES = [
    "log_ac_std",       # pulse strength: spread of the band-passed signal (log scale)
    "band_fraction",    # how much of the signal's variation is inside the heart-rate band
    "acf_peak",         # how strongly the signal repeats at a heart-rate period (0-1)
    "spectral_peak",    # how much band power sits at one dominant frequency (0-1)
    "clipped_fraction", # share of samples stuck at 0 or 4095
]

_SOS = butter(2, BAND_HZ, btype="bandpass", fs=FS, output="sos")


def load_take(path):
    """Read one collect_ppg.py CSV. Returns (meta dict, adc array with NaN for lost samples)."""
    meta, adc = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                key, _, value = line[1:].strip().partition("=")
                meta[key] = value
            elif line.startswith("sample_index"):
                continue
            else:
                cells = line.rstrip("\n").split(",")
                adc.append(float(cells[2]) if cells[2] else math.nan)
    return meta, np.array(adc)


def fill_gaps(x):
    """Replace lost samples (NaN) by straight lines between their neighbours."""
    x = np.asarray(x, dtype=float)
    bad = np.isnan(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def take_windows(x):
    """Cut a whole take into overlapping WINDOW_S windows (list of arrays)."""
    n, step = int(WINDOW_S * FS), int(STEP_S * FS)
    return [x[s:s + n] for s in range(0, len(x) - n + 1, step)]


def window_features(raw):
    """Features for one window of raw ADC samples (length WINDOW_S * FS)."""
    raw = np.asarray(raw, dtype=float)
    clipped = float(np.mean((raw <= 0) | (raw >= ADC_MAX)))
    raw = fill_gaps(raw)
    centered = raw - raw.mean()
    band = sosfiltfilt(_SOS, centered)

    ac_std = float(band.std())
    total_std = float(centered.std())
    band_fraction = ac_std / total_std if total_std > 1e-9 else 0.0

    # Autocorrelation peak over heart-rate periods
    lo = int(FS * 60 / HR_RANGE_BPM[1])
    hi = int(FS * 60 / HR_RANGE_BPM[0])
    energy = float(np.dot(band, band))
    if energy > 1e-9:
        acf = np.array([np.dot(band[:-lag], band[lag:]) for lag in range(lo, min(hi, len(band) - 1))])
        best = int(np.argmax(acf))
        acf_peak = float(max(acf[best] / energy, 0.0))
        hr_bpm = 60 * FS / (lo + best)
    else:
        acf_peak, hr_bpm = 0.0, 0.0

    # Share of band power within +-0.2 Hz of the strongest frequency
    spectrum = np.abs(np.fft.rfft(band * np.hanning(len(band)))) ** 2
    freqs = np.fft.rfftfreq(len(band), 1 / FS)
    in_band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    band_power = spectrum[in_band].sum()
    if band_power > 0:
        peak_f = freqs[in_band][np.argmax(spectrum[in_band])]
        near = in_band & (np.abs(freqs - peak_f) <= 0.2)
        spectral_peak = float(spectrum[near].sum() / band_power)
    else:
        spectral_peak = 0.0

    return {
        "log_ac_std": math.log10(ac_std + 1.0),
        "band_fraction": band_fraction,
        "acf_peak": acf_peak,
        "spectral_peak": spectral_peak,
        "clipped_fraction": clipped,
        "hr_bpm": hr_bpm,   # for reports only, not a model input
    }


def feature_vector(raw):
    """Model input for one window, in FEATURES order."""
    f = window_features(raw)
    return np.array([f[name] for name in FEATURES])
