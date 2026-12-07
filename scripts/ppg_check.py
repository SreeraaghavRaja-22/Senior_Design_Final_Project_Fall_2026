#!/usr/bin/env python3
"""PulsePrint - quick check that PPG data is arriving from the ESP32 and has a pulse.

Records a few seconds, then prints link health, the signal range, the heart rate
and rhythm of each 3 s window, and what the liveness model would say.

Run on the Pi (stop PulsePrint first, they share the serial port):
    sudo systemctl stop pulseprint
    python3 ppg_check.py            # 8 s
    python3 ppg_check.py --seconds 5
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.join(HERE, "..", "Data_Training")
sys.path.insert(0, TRAINING)

import preprocess as pp                                   # noqa: E402
from liveness import LivenessModel                        # noqa: E402
from pi_ppg_receiver import PPGLink, SAMPLE_RATE_HZ       # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Check incoming PPG data")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--port", default="/dev/serial0")
    args = parser.parse_args()

    link = PPGLink(port=args.port)
    link.start()
    time.sleep(args.seconds + 0.5)
    rows = link.window(args.seconds)
    stats = link.stats()
    link.stop()

    print("Link:", stats)
    if not rows:
        print("NO PPG DATA. Check the ESP32 is running the PPG firmware (binary frames "
              "starting AA 55), the TX/RX/GND wiring, and that nothing else is using the port.")
        return

    adc = np.array([r[1] for r in rows], dtype=float)
    finger = np.array([r[2] for r in rows], dtype=float)
    clipped = np.mean((adc <= 0) | (adc >= pp.ADC_MAX))
    print(f"Samples: {len(adc)} (~{len(adc) / args.seconds:.0f}/s, expected {SAMPLE_RATE_HZ}/s)  "
          f"finger flag on {finger.mean():.0%} of the time")
    print(f"ADC: min {np.nanmin(adc):.0f}  max {np.nanmax(adc):.0f}  "
          f"mean {np.nanmean(adc):.0f}  clipped {clipped:.1%}")

    n, step = int(pp.WINDOW_S * pp.FS), int(pp.STEP_S * pp.FS)
    print("Windows (a real finger usually gives a steady HR above 40 and rhythm above ~0.3):")
    for i, start in enumerate(range(0, len(adc) - n + 1, step)):
        f = pp.window_features(adc[start:start + n])
        print(f"  {i}: HR {f['hr_bpm']:4.0f} bpm   pulse strength {f['log_ac_std']:.2f}   "
              f"rhythm {f['acf_peak']:.2f}")

    model = LivenessModel(os.path.join(TRAINING, "models", "liveness_baseline.json"))
    r = model.check(adc)
    print(f"Model: {'LIVE' if r['live'] else 'SPOOF'} ({r['reason']})  p(live) {r['p_live']:.2f}  "
          f"HR {r['hr_bpm']:.0f} bpm  spread {r['hr_spread']:.1f} bpm")


if __name__ == "__main__":
    main()
