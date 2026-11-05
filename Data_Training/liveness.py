"""PulsePrint - run the trained liveness model with numpy only (Pi or Mac).

    from liveness import LivenessModel
    model = LivenessModel("models/liveness_baseline.json")
    result = model.check(raw_adc)   # raw ADC samples from one check (>= 5 s)
    result["live"], result["p_live"], result["hr_bpm"], result["reason"]

A check passes only if ALL hold:
  1. the signal isn't saturated: at most max_clipped_fraction of samples at
     0 or 4095. A clipped signal can't be judged, and a strong steady
     oscillation (e.g. light flicker or a floating input) clips and would
     otherwise look like a perfect pulse.
  2. the model's average p(live) over the check's 3 s windows >= threshold
  3. the heart rate stays steady: its spread across those windows is below
     max_hr_spread_bpm. A real pulse gives the same rate in every window;
     objects and noise give a rate that jumps around.
"""
import json

import numpy as np

import preprocess as pp

DEFAULT_MAX_HR_SPREAD_BPM = 20.0
DEFAULT_MAX_CLIPPED_FRACTION = 0.01


class LivenessModel:
    def __init__(self, path):
        with open(path) as f:
            m = json.load(f)
        if m["features"] != pp.FEATURES:
            raise ValueError("model was trained with different features than preprocess.py")
        if m["fs"] != pp.FS or m["window_s"] != pp.WINDOW_S:
            raise ValueError("model was trained with a different sample rate or window length")
        self.mean = np.array(m["mean"])
        self.scale = np.array(m["scale"])
        self.coef = np.array(m["coef"])
        self.intercept = m["intercept"]
        self.threshold = m["threshold"]
        self.max_hr_spread = m.get("max_hr_spread_bpm", DEFAULT_MAX_HR_SPREAD_BPM)
        self.max_clipped = m.get("max_clipped_fraction", DEFAULT_MAX_CLIPPED_FRACTION)
        self.check_seconds = m.get("check_seconds", 8.0)

    def predict_proba(self, X):
        """Probability of 'live' for rows of feature vectors."""
        z = (np.atleast_2d(X) - self.mean) / self.scale @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    def window_probability(self, raw_window):
        return float(self.predict_proba(pp.feature_vector(raw_window))[0])

    def decide(self, probs, hrs, clipped=0.0):
        """Check-level decision from per-window probabilities, heart-rate estimates
        and the fraction of clipped samples."""
        p_live = float(np.mean(probs))
        spread = float(np.std(hrs))
        if clipped > getattr(self, "max_clipped", DEFAULT_MAX_CLIPPED_FRACTION):
            reason = "signal clipped"
        elif p_live < self.threshold:
            reason = "no pulse"
        elif spread >= self.max_hr_spread:
            reason = "unsteady rhythm"
        else:
            reason = "pulse"
        return {"live": reason == "pulse", "p_live": p_live, "hr_bpm": float(np.median(hrs)),
                "hr_spread": spread, "clipped": float(clipped), "windows": len(probs),
                "reason": reason}

    def check(self, raw):
        """Score a whole check (raw ADC samples, at least 5 s for 3 windows)."""
        raw = np.asarray(raw, dtype=float)
        windows = pp.take_windows(raw)
        if len(windows) < 3:
            raise ValueError("need at least 3 windows (5 s) for a check")
        good = raw[~np.isnan(raw)]
        clipped = float(np.mean((good <= 0) | (good >= pp.ADC_MAX))) if len(good) else 1.0
        feats = [pp.window_features(w) for w in windows]
        X = np.array([[f[n] for n in pp.FEATURES] for f in feats])
        return self.decide(self.predict_proba(X), [f["hr_bpm"] for f in feats], clipped)
