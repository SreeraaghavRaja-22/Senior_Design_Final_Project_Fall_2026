#!/usr/bin/env python3
"""PulsePrint - main program on the Pi: checks whether a real finger is on the sensor.

Each check:
  1. WAITING   OLED shows the live trace and "PLACE FINGER".
  2. CHECKING  started by the ESP32's session flag turning on (a finger on the
               fingerprint sensor), or by pressing Enter in this terminal.
               Records CHECK_S seconds of PPG.
  3. RESULT    The pulse is LIVE only if BOTH: the model's average p(live) over
               the 3 s windows >= threshold, AND the heart rate stays steady
               across the windows (spread < 20 bpm). The ESP32 is told
               RESULT,LIVE / RESULT,SPOOF / RESULT,RETRY. The final verdict also
               uses the fingerprint result from the ESP32's FP event (same rule
               as the ESP32):
               GRANTED -> live pulse + matched print: success chime
               DENIED  -> live pulse + unknown print (or no FP result): error tones
               SPOOF   -> no live pulse, whatever the print: error tones
                          (OLED says "FP OK - NO HEARTBEAT" if the print matched)
               RETRY   -> too many lost samples or the ESP32 restarted
               LIVE_NO_FP -> Enter-key test (no fingerprint): success chime
  Then back to WAITING. Every check is appended to ~/ppg_data/attempts.csv and
  its raw samples are saved in ~/ppg_data/checks/ (to study wrong answers).

Run (from scripts/, after stopping pi_ppg_receiver.py / collect_ppg.py):
    python3 pulseprint.py
Options: --check-seconds 6  --model PATH  --no-sound  --no-oled  --ymin/--ymax

Needs (all already on the Pi): numpy, scipy, oled_text.py, pi_ppg_receiver.py,
collect_ppg.py, and ../Data_Training/{preprocess.py, liveness.py,
models/liveness_baseline.json}.

Timing: the ESP32 stops waiting 12 s after a scan starts (9 s PPG window + 3 s
ML_REPLY_TIMEOUT_MS). The Pi replies at ~7.5-10.5 s (1-4 s settle until the
signal stops clipping + 6 s record + model). If --check-seconds or SETTLE_MAX_S
grows, raise PPG_WINDOW_S or ML_REPLY_TIMEOUT_MS on the ESP32 by the same amount.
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
# Wait for the finger-placement swing to pass before recording (see wait_for_settle).
# The ESP32 must keep waiting for the reply at least SETTLE_MAX_S + check seconds + ~1 s.
SETTLE_MIN_S = 1.0
SETTLE_MAX_S = 4.0
SETTLE_QUIET_S = 0.5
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
                waited = self.wait_for_settle()
                print(f"  settled after {waited:.1f} s")
                return "finger"
            was_on = now_on
            time.sleep(0.05)

    def wait_for_settle(self):
        """After a finger lands, the signal swings to 0 / 4095 for 1-3 s while the
        front end recovers. Wait until the last SETTLE_QUIET_S has no clipped
        samples (at least SETTLE_MIN_S, at most SETTLE_MAX_S), so the recording
        starts on a usable signal. Returns the seconds waited."""
        self.status = "HOLD STILL..."
        start = time.monotonic()
        need = int(SETTLE_QUIET_S * pp.FS)
        while True:
            waited = time.monotonic() - start
            if waited >= SETTLE_MAX_S:
                return waited
            if waited >= SETTLE_MIN_S:
                recent = [r[1] for r in self.link.window(SETTLE_QUIET_S)]
                recent = [a for a in recent if a == a]          # drop lost samples (NaN)
                if len(recent) >= need * 0.9 and not any(a <= 0 or a >= pp.ADC_MAX for a in recent):
                    return waited
            time.sleep(0.05)

    # ---------- one check ----------
    def check(self, trigger):
        play(self.start_sound, self.sound)
        started = datetime.datetime.now()
        rows, delta = record_take(self.link, self.args.check_seconds, self.view)
        adc = np.array([r[1] for r in rows])
        windows = pp.take_windows(adc)
        lost = delta["lost"] / max(len(rows), 1)
        if len(windows) < 3 or delta["restarts"] or lost > MAX_LOST_FRACTION:
            self.link.send_line("RESULT,RETRY")
            return "RETRY", None, delta, None, None
        result = self.model.check(adc)
        # Reply before saving: the ESP32 stops waiting 3 s after its 6 s PPG window.
        # It only understands LIVE / SPOOF / RETRY and combines the fingerprint itself.
        live_word = "LIVE" if result["live"] else "SPOOF"
        self.link.send_line(f"RESULT,{live_word},{result['p_live']:.2f}")
        # The FP event arrives ~0.5-1 s into the scan, long before recording ends.
        # Enter-key tests have no fingerprint, so they ignore it.
        fp = self.link.fp_result if trigger == "finger" else None
        fp_id = fp[1] if fp else None
        verdict = self.decide(result, fp_id, trigger)
        path = self.save(rows, started, verdict, result, delta, fp_id)
        return verdict, result, delta, path, fp_id

    def save(self, rows, started, verdict, result, delta, fp_id=None):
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
            "reason": result["reason"], "fp_id": "" if fp_id is None else fp_id,
        })
        return path

    def decide(self, result, fp_id, trigger):
        """Same rule as the ESP32:
            pulse SPOOF                     -> SPOOF
            pulse LIVE, fp_id 0 or -1       -> DENIED  (no match / capture failed)
            pulse LIVE, fp_id > 0           -> GRANTED (matched stored ID)
        Enter-key tests have no fingerprint and give LIVE_NO_FP. A sensor-started
        check whose FP event never arrived counts as DENIED, never as a pass."""
        if not result["live"]:
            return "SPOOF"
        if trigger != "finger":
            return "LIVE_NO_FP"
        return "GRANTED" if fp_id is not None and fp_id > 0 else "DENIED"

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
                verdict, result, delta, path, fp_id = self.check(trigger)
                if verdict == "RETRY":
                    self.status = "RETRY: signal lost"
                    print(f"  RETRY: {delta['lost']} samples lost / restarts {delta['restarts']}")
                    play(self.bad_sound, self.sound)
                else:
                    r = result
                    if verdict == "GRANTED":
                        self.status = f"GRANTED {r['hr_bpm']:.0f}bpm"
                    elif verdict == "DENIED":
                        self.status = "DENIED: unknown print"
                    elif verdict == "LIVE_NO_FP":
                        self.status = f"LIVE {r['hr_bpm']:.0f}bpm (no FP)"
                    elif fp_id is not None and fp_id > 0 and r["reason"] != "signal clipped":
                        # Known print, no pulse: e.g. a fake finger carrying a real print
                        self.status = "FP OK - NO HEARTBEAT"
                    elif fp_id is not None and fp_id > 0:
                        self.status = "FP OK - SIG CLIPPED"
                    elif r["reason"] == "signal clipped":
                        self.status = "SPOOF clipped"
                    elif r["reason"] == "unsteady rhythm":
                        self.status = f"SPOOF unsteady {r['hr_spread']:.0f}"
                    else:
                        self.status = f"SPOOF p={r['p_live']:.2f}"
                    fp_text = "no FP event" if fp_id is None else f"FP id {fp_id}"
                    print(f"  {verdict} ({r['reason']}, {fp_text})  p(live) {r['p_live']:.2f}  "
                          f"HR {r['hr_bpm']:.0f} bpm, spread {r['hr_spread']:.1f} bpm  "
                          f"({r['windows']} windows)  saved {path}")
                    ok = verdict in ("GRANTED", "LIVE_NO_FP")
                    play(self.ok_sound if ok else self.bad_sound, self.sound)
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
    parser.add_argument("--check-seconds", type=float, default=6.0,
                        help="seconds recorded per check (at least 5; matches the ESP32's "
                             "6 s window, which only waits 3 s more for the result)")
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
