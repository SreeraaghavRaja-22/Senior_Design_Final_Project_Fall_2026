"""PulsePrint - run the small neural network (MLP) liveness model with numpy only.

    from liveness_mlp import MLPLivenessModel
    model = MLPLivenessModel("mlp_test/liveness_mlp.json")
    result = model.check(raw_adc)   # same result dict as liveness.LivenessModel

Same features, check rules (clipping, average p(live) >= threshold, steady heart
rate) and output as the logistic regression in ../liveness.py. Only the step from
features to p(live) differs: fully connected layers with ReLU on the hidden
layers and a sigmoid on the output. The JSON holds plain numbers written by
train_mlp.py, so the Pi needs only numpy (no scikit-learn, PyTorch or TensorFlow).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Data_Training/

import preprocess as pp                                                          # noqa: E402
from liveness import DEFAULT_MAX_CLIPPED_FRACTION, DEFAULT_MAX_HR_SPREAD_BPM, LivenessModel  # noqa: E402


class MLPLivenessModel(LivenessModel):
    def __init__(self, path):
        with open(path) as f:
            m = json.load(f)
        if m.get("type") != "mlp":
            raise ValueError("not an MLP model file (use liveness.LivenessModel)")
        if m["features"] != pp.FEATURES:
            raise ValueError("model was trained with different features than preprocess.py")
        if m["fs"] != pp.FS or m["window_s"] != pp.WINDOW_S:
            raise ValueError("model was trained with a different sample rate or window length")
        self.mean = np.array(m["mean"])
        self.scale = np.array(m["scale"])
        self.weights = [np.array(w) for w in m["weights"]]
        self.biases = [np.array(b) for b in m["biases"]]
        self.threshold = m["threshold"]
        self.max_hr_spread = m.get("max_hr_spread_bpm", DEFAULT_MAX_HR_SPREAD_BPM)
        self.max_clipped = m.get("max_clipped_fraction", DEFAULT_MAX_CLIPPED_FRACTION)

    def predict_proba(self, X):
        """Probability of 'live' for rows of feature vectors."""
        h = (np.atleast_2d(X) - self.mean) / self.scale
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(h @ W + b, 0.0)                 # ReLU
        z = (h @ self.weights[-1] + self.biases[-1])[:, 0]
        return 1 / (1 + np.exp(-z))                        # sigmoid
