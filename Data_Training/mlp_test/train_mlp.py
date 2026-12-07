#!/usr/bin/env python3
"""PulsePrint - train a small neural network (MLP) and compare it with the
logistic regression baseline, on exactly the same data and held-out tests.

Run from Data_Training/:   venv/bin/python mlp_test/train_mlp.py
Reads data/raw/*.csv (same as train_baseline.py). Writes only into mlp_test/:
    mlp_test/liveness_mlp.json   plain-number MLP (run it with liveness_mlp.py)
    mlp_test/mlp_report.txt      the comparison below
It does not touch the baseline model or its report.

Every model sees the same 5 hand-crafted features per 3 s window
(preprocess.py) and the same folds: each fold holds out one whole person (all
their live takes) plus one whole spoof take. Neural networks start from random
weights, so each MLP is trained with several seeds and the spread is reported.
"""
import itertools
import json
import os
import sys

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # Data_Training/: preprocess, liveness, train_baseline

import preprocess as pp                                                    # noqa: E402
from liveness import LivenessModel                                         # noqa: E402
from liveness_mlp import MLPLivenessModel                                  # noqa: E402
from train_baseline import (MAX_CLIPPED_FRACTION, MAX_HR_SPREAD_BPM, THRESHOLD,  # noqa: E402
                            load_dataset, new_model, rates)

SEEDS = [0, 1, 2, 3, 4]
CHECK_LENGTHS_S = [6.0, 8.0]
ALPHA = 0.1                     # L2 weight penalty: keeps a tiny dataset from being memorized
EXPORT_LAYERS = (8,)            # the MLP saved for the Pi


def new_mlp(layers, seed):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=layers, activation="relu",
                                       solver="lbfgs", alpha=ALPHA, max_iter=5000,
                                       random_state=seed))


def n_params(layers, n_in):
    sizes = [n_in, *layers, 1]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def evaluate(make, rows, X, y, takes, hr, people, spoof_takes):
    """Held-out window-level and check-level FAR/FRR for one model recipe."""
    rule = LivenessModel.__new__(LivenessModel)
    rule.threshold, rule.max_hr_spread, rule.max_clipped = THRESHOLD, MAX_HR_SPREAD_BPM, MAX_CLIPPED_FRACTION
    clip_col = pp.FEATURES.index("clipped_fraction")
    all_y, all_p = [], []
    checks = {c: {"live": [0, 0], "spoof": [0, 0]} for c in CHECK_LENGTHS_S}
    for person, spoof in itertools.product(people, spoof_takes):
        test = np.array([(r["label"] == 1 and r["subject"] == person) or r["take"] == spoof
                         for r in rows])
        model = make().fit(X[~test], y[~test])
        all_y.append(y[test])
        all_p.append(model.predict_proba(X[test])[:, 1])
        for take in set(takes[test]):
            idx = np.where(takes == take)[0]
            p = model.predict_proba(X[idx])[:, 1]
            kind = "live" if y[idx[0]] == 1 else "spoof"
            for c in CHECK_LENGTHS_S:
                n_win = int(c - pp.WINDOW_S) + 1
                for i in range(len(idx) - n_win + 1):
                    clip = X[idx][i:i + n_win, clip_col].mean()
                    passed = rule.decide(p[i:i + n_win], hr[idx][i:i + n_win], clip)["live"]
                    checks[c][kind][0] += passed
                    checks[c][kind][1] += 1
    far, frr = rates(np.concatenate(all_y), np.concatenate(all_p))
    return {"far": far, "frr": frr, "checks": checks}


def main():
    rows = load_dataset()
    X = np.array([r["x"] for r in rows])
    y = np.array([r["label"] for r in rows])
    takes = np.array([r["take"] for r in rows])
    hr = np.array([r["hr_bpm"] for r in rows])
    people = sorted({r["subject"] for r in rows if r["label"] == 1})
    spoof_takes = sorted({r["take"] for r in rows if r["label"] == 0})
    args = (rows, X, y, takes, hr, people, spoof_takes)

    out = []
    def report(line=""):
        print(line)
        out.append(line)

    report(f"Dataset: {len(set(takes))} takes -> {len(rows)} windows of {pp.WINDOW_S:.0f} s "
           f"({int(y.sum())} live, {int((1 - y).sum())} spoof), {X.shape[1]} features per window")
    report(f"Folds: {len(people) * len(spoof_takes)} (unseen person + unseen spoof take each)")
    report()

    recipes = [("Logistic regression (baseline)", None, lambda seed: new_model(), [0])]
    for layers in [(8,), (16, 8)]:
        recipes.append((f"MLP {'-'.join(map(str, layers))} ReLU", layers,
                        lambda seed, l=layers: new_mlp(l, seed), SEEDS))

    header = f"  {'model':<32}{'params':>7}{'win FAR':>9}{'win FRR':>9}"
    for c in CHECK_LENGTHS_S:
        header += f"{f'{c:.0f}s FAR':>10}{f'{c:.0f}s FRR':>10}"
    report("Held-out results (FAR = fakes accepted, FRR = real fingers rejected;")
    report("'win' = single 3 s windows, 'Ns' = full checks with the Pi's rules).")
    report("MLP rows: one line per random seed, then the mean.")
    report(header)

    def fmt_counts(ch, kind):
        acc, tot = ch[kind]
        bad = acc if kind == "spoof" else tot - acc
        return f"{bad:>3}/{tot:<4}"

    for name, layers, make, seeds in recipes:
        params = X.shape[1] + 1 if layers is None else n_params(layers, X.shape[1])
        results = []
        for seed in seeds:
            res = evaluate(lambda: make(seed), *args)
            results.append(res)
            label = name if layers is None else f"{name} seed {seed}"
            line = f"  {label:<32}{params:>7}{res['far']:>9.1%}{res['frr']:>9.1%}"
            for c in CHECK_LENGTHS_S:
                line += f"{fmt_counts(res['checks'][c], 'spoof'):>10}{fmt_counts(res['checks'][c], 'live'):>10}"
            report(line)
        if len(results) > 1:
            line = (f"  {name + ' mean':<32}{params:>7}"
                    f"{np.mean([r['far'] for r in results]):>9.1%}"
                    f"{np.mean([r['frr'] for r in results]):>9.1%}")
            for c in CHECK_LENGTHS_S:
                far_c = np.mean([r["checks"][c]["spoof"][0] / r["checks"][c]["spoof"][1] for r in results])
                frr_c = np.mean([1 - r["checks"][c]["live"][0] / r["checks"][c]["live"][1] for r in results])
                line += f"{far_c:>10.1%}{frr_c:>10.1%}"
            report(line)
        report()

    # Final MLP on all data, for the Pi
    model = new_mlp(EXPORT_LAYERS, SEEDS[0]).fit(X, y)
    scaler = model.named_steps["standardscaler"]
    mlp = model.named_steps["mlpclassifier"]
    path = os.path.join(HERE, "liveness_mlp.json")
    with open(path, "w") as f:
        json.dump({"type": "mlp", "layers": list(EXPORT_LAYERS), "activation": "relu",
                   "alpha": ALPHA, "seed": SEEDS[0],
                   "features": pp.FEATURES, "mean": scaler.mean_.tolist(),
                   "scale": scaler.scale_.tolist(),
                   "weights": [w.tolist() for w in mlp.coefs_],
                   "biases": [b.tolist() for b in mlp.intercepts_],
                   "threshold": THRESHOLD, "max_hr_spread_bpm": MAX_HR_SPREAD_BPM,
                   "max_clipped_fraction": MAX_CLIPPED_FRACTION,
                   "fs": pp.FS, "window_s": pp.WINDOW_S, "band_hz": list(pp.BAND_HZ),
                   "trained_on": sorted(set(takes))}, f, indent=2)

    # The numpy version must give the same answers as scikit-learn
    check = MLPLivenessModel(path)
    diff = np.max(np.abs(check.predict_proba(X) - model.predict_proba(X)[:, 1]))
    report(f"Exported MLP {'-'.join(map(str, EXPORT_LAYERS))} (seed {SEEDS[0]}, all data) -> "
           f"mlp_test/liveness_mlp.json; numpy vs scikit-learn max difference {diff:.2e}")
    if diff > 1e-6:
        sys.exit("ERROR: exported model doesn't match")

    with open(os.path.join(HERE, "mlp_report.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("Saved mlp_test/liveness_mlp.json and mlp_test/mlp_report.txt")


if __name__ == "__main__":
    main()
