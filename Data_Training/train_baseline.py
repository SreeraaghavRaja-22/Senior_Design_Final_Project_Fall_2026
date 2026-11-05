#!/usr/bin/env python3
"""PulsePrint - train and evaluate the baseline liveness model on the Mac.

Hand-crafted pulse features (preprocess.py) + logistic regression.

Run from Data_Training/:   venv/bin/python train_baseline.py
Reads data/raw/*.csv and writes models/liveness_baseline.joblib and
models/baseline_report.txt.

Evaluation never mixes one take's windows between train and test. Each fold
holds out one whole person (all their live takes) plus one whole spoof take,
trains on everything else, and tests on the held-out data.
"""
import glob
import itertools
import os
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import preprocess as pp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "raw")
MODELS = os.path.join(HERE, "models")
THRESHOLD = 0.5   # probability of "live" needed to accept


def load_dataset():
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        meta, adc = pp.load_take(path)
        take = os.path.basename(path).rsplit("_", 1)[0]   # e.g. live_elvin_s01
        for w in pp.take_windows(adc):
            f = pp.window_features(w)
            rows.append({
                "take": take,
                "label": 1 if meta["label"] == "live" else 0,
                "subject": meta["subject"],
                "spoof_type": meta.get("spoof_type", ""),
                "x": [f[n] for n in pp.FEATURES],
                "hr_bpm": f["hr_bpm"],
            })
    if not rows:
        sys.exit(f"No takes found in {DATA}")
    return rows


def new_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))


def rates(y, p):
    """False accept rate (spoof called live) and false reject rate (live called spoof)."""
    pred = p >= THRESHOLD
    spoof, live = y == 0, y == 1
    far = float(np.mean(pred[spoof])) if spoof.any() else float("nan")
    frr = float(np.mean(~pred[live])) if live.any() else float("nan")
    return far, frr


def main():
    rows = load_dataset()
    X = np.array([r["x"] for r in rows])
    y = np.array([r["label"] for r in rows])
    takes = np.array([r["take"] for r in rows])
    people = sorted({r["subject"] for r in rows if r["label"] == 1})
    spoof_takes = sorted({r["take"] for r in rows if r["label"] == 0})

    out = []
    def report(line=""):
        print(line)
        out.append(line)

    report(f"Dataset: {len(set(takes))} takes -> {len(rows)} windows of {pp.WINDOW_S:.0f} s "
           f"({int(y.sum())} live, {int((1 - y).sum())} spoof)")
    report(f"People: {', '.join(people)} | spoof takes: {', '.join(spoof_takes)}")
    report()
    report("Per-take feature averages:")
    report(f"  {'take':<24}" + "".join(f"{n:>17}" for n in pp.FEATURES) + f"{'hr_bpm':>9}")
    for take in sorted(set(takes)):
        m = takes == take
        hr = np.mean([r["hr_bpm"] for r, keep in zip(rows, m) if keep])
        report(f"  {take:<24}" + "".join(f"{v:>17.3f}" for v in X[m].mean(axis=0)) + f"{hr:>9.0f}")

    # Cross-validation: hold out one person + one spoof take per fold
    report()
    report("Held-out evaluation (each fold: unseen person + unseen spoof take):")
    all_y, all_p = [], []
    take_results = {}
    for person, spoof in itertools.product(people, spoof_takes):
        test = np.array([(r["label"] == 1 and r["subject"] == person) or r["take"] == spoof
                         for r in rows])
        model = new_model().fit(X[~test], y[~test])
        p = model.predict_proba(X[test])[:, 1]
        far, frr = rates(y[test], p)
        report(f"  test {person:>6} + {spoof:<22} FAR {far:5.1%}  FRR {frr:5.1%}")
        all_y.append(y[test])
        all_p.append(p)
        for take in set(takes[test]):
            take_results.setdefault(take, []).append(float(p[takes[test] == take].mean()))

    far, frr = rates(np.concatenate(all_y), np.concatenate(all_p))
    report(f"  {'overall (window level)':<31} FAR {far:5.1%}  FRR {frr:5.1%}")
    report()
    report("Per-take decision (average live probability over its windows, held out):")
    for take, ps in sorted(take_results.items()):
        prob = float(np.mean(ps))
        truth = "live" if take.startswith("live") else "spoof"
        verdict = "live" if prob >= THRESHOLD else "spoof"
        mark = "ok" if verdict == truth else "WRONG"
        report(f"  {take:<24} p(live) {prob:4.2f} -> {verdict:<5} ({mark})")

    # Final model on all data, for the Pi
    model = new_model().fit(X, y)
    coefs = model.named_steps["logisticregression"].coef_[0]
    report()
    report("Final model weights (standardized features; + pushes toward live):")
    for name, c in sorted(zip(pp.FEATURES, coefs), key=lambda t: -abs(t[1])):
        report(f"  {name:<17} {c:+.2f}")

    os.makedirs(MODELS, exist_ok=True)
    joblib.dump({"model": model, "features": pp.FEATURES, "threshold": THRESHOLD,
                 "fs": pp.FS, "window_s": pp.WINDOW_S, "band_hz": pp.BAND_HZ,
                 "trained_on": sorted(set(takes))},
                os.path.join(MODELS, "liveness_baseline.joblib"))
    with open(os.path.join(MODELS, "baseline_report.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"\nSaved models/liveness_baseline.joblib and models/baseline_report.txt")


if __name__ == "__main__":
    main()
