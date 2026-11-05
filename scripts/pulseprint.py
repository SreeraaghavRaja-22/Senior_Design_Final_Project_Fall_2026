#!/usr/bin/env python3
"""PulsePrint - main program on the Pi: checks whether a real finger is on the sensor.

Each check:
  1. WAITING   OLED shows the live trace and "PLACE FINGER".
  2. CHECKING  started by the fingerprint sensor's finger flag turning on, or by
               pressing Enter in this terminal. Records CHECK_S seconds of PPG.
  3. RESULT    LIVE only if BOTH: the model's average p(live) over the 3 s
               windows >= threshold, AND the heart rate stays steady across
               the windows (spread < 20 bpm; objects and noise jump around).
               LIVE  -> success chime, "LIVE 72bpm p=0.97" on the OLED
               SPOOF -> error tones,  "SPOOF p=0.08" or "SPOOF unsteady 41"
               RETRY -> too many lost samples or the ESP32 restarted
  Then back to WAITING. Every check is appended to ~/ppg_data/attempts.csv and
  its raw samples are saved in ~/ppg_data/checks/ (to study wrong answers).

Run (from scripts/, after stopping pi_ppg_receiver.py / collect_ppg.py):
    python3 pulseprint.py
Options: --check-seconds 8  --model PATH  --no-sound  --no-oled  --ymin/--ymax

Needs (all already on the Pi): numpy, scipy, oled_text.py, pi_ppg_receiver.py,
collect_ppg.py, and ../Data_Training/{preprocess.py, liveness.py,
models/liveness_baseline.json}.

Later: when the ESP32 sends fingerprint-match frames, accept only if the
fingerprint matches AND the PPG says LIVE (see decide() below).
"""
import argparse
import datetime
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.join(HERE, "..", "Data_Training")
sys.path.insert(0, TRAINING)

import preprocess as pp                                   # noqa: E402
from liveness import LivenessModel                        # noqa: E402
from pi_ppg_receiver import PPGLink, Y_MIN, Y_MAX         # noqa: E402
from collect_ppg import OledView, beep_file, play, record_take, save_take   # noqa: E402

RESULT_HOLD_S = 3.0     # how long LIVE / SPOOF stays on the OLED
MAX_LOST_FRACTION = 0.05
LOG_PATH = os.path.expanduser("~/ppg_data/attempts.csv")
CHECKS_DIR = os.path.expanduser("~/ppg_data/checks")   # raw samples of every check


class PulsePrint:
    def __init__(self, args):
        self.args = args
        self.model = LivenessModel(args.model)
        self.link = PPGLink(args.port, history_s=int(args.check_seconds) + 15)
        self.status = "PLACE FINGER"
        self.view = None
        self.enter = threading.Event()
        self.sound = not args.no_sound
        self.ok_sound = beep_file("live", [(1047, 0.10), (1319, 0.10), (1568, 0.22)])
        self.bad_sound = beep_file("spoof", [(880, 0.18), (None, 0.04), (622, 0.35)])
        self.start_sound = beep_file("start", [(1320, 0.15)])

    # ---------- display ----------
    def status_line(self):
        if self.view and self.view.progress:
            done, total = self.view.progress
            return f"CHECKING {done:2.0f}/{total:.0f}s"
        return self.status

    # ---------- triggers ----------
    def _read_enter(self):
        for _ in sys.stdin:
            self.enter.set()

    def wait_for_trigger(self):
        """Block until Enter is pressed or the finger flag turns on (rising edge)."""
        was_on = self.link.finger
        while True:
            if self.enter.is_set():
                return "enter"
            now_on = self.link.finger
            if now_on and not was_on and self.link.link_alive():
                time.sleep(0.5)   # let the finger settle before recording
                return "finger"
            was_on = now_on
            time.sleep(0.05)

    # ---------- one check ----------
    def check(self):
        play(self.start_sound, self.sound)
        started = datetime.datetime.now()
        rows, delta = record_take(self.link, self.args.check_seconds, self.view)
        adc = np.array([r[1] for r in rows])
        windows = pp.take_windows(adc)
        lost = delta["lost"] / max(len(rows), 1)
        if len(windows) < 3 or delta["restarts"] or lost > MAX_LOST_FRACTION:
            return "RETRY", None, delta, None
        result = self.model.check(adc)
        verdict = self.decide(result)
        path = self.save(rows, started, verdict, result, delta)
        return verdict, result, delta, path

    def save(self, rows, started, verdict, result, delta):
        """Keep the raw check so wrong answers can be studied and added to training."""
        os.makedirs(CHECKS_DIR, exist_ok=True)
        path = os.path.join(CHECKS_DIR, f"check_{started:%Y%m%d-%H%M%S}_{verdict.lower()}.csv")
        save_take(path, rows, {
            "label": "unknown", "subject": "", "spoof_type": "", "finger": "",
            "session": 0, "start_time": started.isoformat(timespec="seconds"),
            "sample_rate_hz": pp.FS, "samples": len(rows),
            "lost_samples": delta["lost"], "crc_errors": delta["crc_errors"],
            "verdict": verdict, "p_live": f"{result['p_live']:.3f}",
            "hr_bpm": f"{result['hr_bpm']:.0f}", "hr_spread_bpm": f"{result['hr_spread']:.1f}",
            "reason": result["reason"],
        })
        return path

    def decide(self, result):
        # Fingerprint match will be combined here later: LIVE only if both pass.
        return "LIVE" if result["live"] else "SPOOF"

    def log(self, trigger, verdict, result, delta):
        new = not os.path.exists(LOG_PATH)
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        r = result or {}
        with open(LOG_PATH, "a") as f:
            if new:
                f.write("time,trigger,verdict,reason,p_live,hr_bpm,hr_spread_bpm,windows,lost_samples\n")
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')},{trigger},{verdict},"
                    f"{r.get('reason', '')},{r.get('p_live', float('nan')):.3f},"
                    f"{r.get('hr_bpm', float('nan')):.0f},{r.get('hr_spread', float('nan')):.1f},"
                    f"{r.get('windows', 0)},{delta['lost']}\n")

    # ---------- main loop ----------
    def run(self):
        self.link.start()
        print("Waiting for the ESP32...", end="", flush=True)
        for _ in range(50):
            if self.link.link_alive():
                break
            time.sleep(0.1)
        if not self.link.link_alive():
            print("\nNO DATA: check the ESP32, TX/RX and ground, and that no other "
                  "PPG script is running.")
            self.link.stop()
            return
        print(" connected.")

        if not self.args.no_oled:
            self.view = OledView(self.link, self.args.ymin, self.args.ymax,
                                 self.args.invert, status_fn=self.status_line)
            self.view.start()
        threading.Thread(target=self._read_enter, daemon=True).start()
        print(f"Ready. Place a finger and press Enter (or touch the fingerprint sensor). "
              f"Each check takes {self.args.check_seconds:.0f} s. Ctrl+C to quit.")

        try:
            while True:
                self.status = "PLACE FINGER"
                trigger = self.wait_for_trigger()
                print(f"\nChecking ({trigger})...")
                verdict, result, delta, path = self.check()
                if verdict == "RETRY":
                    self.status = "RETRY: signal lost"
                    print(f"  RETRY: {delta['lost']} samples lost / restarts {delta['restarts']}")
                    play(self.bad_sound, self.sound)
                else:
                    r = result
                    if verdict == "LIVE":
                        self.status = f"LIVE {r['hr_bpm']:.0f}bpm p={r['p_live']:.2f}"
                    elif r["reason"] == "signal clipped":
                        self.status = "SPOOF clipped"
                    elif r["reason"] == "unsteady rhythm":
                        self.status = f"SPOOF unsteady {r['hr_spread']:.0f}"
                    else:
                        self.status = f"SPOOF p={r['p_live']:.2f}"
                    print(f"  {verdict} ({r['reason']})  p(live) {r['p_live']:.2f}  "
                          f"HR {r['hr_bpm']:.0f} bpm, spread {r['hr_spread']:.1f} bpm  "
                          f"({r['windows']} windows)  saved {path}")
                    play(self.ok_sound if verdict == "LIVE" else self.bad_sound, self.sound)
                self.log(trigger, verdict, result, delta)
                time.sleep(RESULT_HOLD_S)
                self.enter.clear()   # ignore Enter presses made during the check
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            if self.view:
                self.view.stop()
            self.link.stop()


def main():
    parser = argparse.ArgumentParser(description="PulsePrint liveness check")
    parser.add_argument("--model", default=os.path.join(TRAINING, "models", "liveness_baseline.json"))
    parser.add_argument("--check-seconds", type=float, default=8.0,
                        help="seconds recorded per check (at least 5; 8 tested best)")
    parser.add_argument("--port", default="/dev/serial0")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--no-oled", action="store_true")
    parser.add_argument("--ymin", type=int, default=Y_MIN)
    parser.add_argument("--ymax", type=int, default=Y_MAX)
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()
    if args.check_seconds < pp.WINDOW_S + 2 * pp.STEP_S:
        parser.error("--check-seconds must be at least 5 (3 windows for the heart-rate check)")
    PulsePrint(args).run()


if __name__ == "__main__":
    main()
