#!/usr/bin/env python3
"""PulsePrint - record labeled PPG takes for training the liveness model.

Each take is saved as one CSV with the labels in a header, e.g.
    ~/ppg_data/raw/live_p01_s03_20261105-142233.csv
    ~/ppg_data/raw/spoof_silicone_s01_20261105-150110.csv

Run on the Pi (stop pi_ppg_receiver.py first, they share the serial port):
    python3 collect_ppg.py --label live  --subject p01
    python3 collect_ppg.py --label spoof --subject spoof --spoof-type silicone
Press Enter to start each take, q + Enter to quit. A high beep through the DAC
marks the start of a take and a low double beep marks the end. The OLED shows
the live trace the whole time, with REC progress and FINGER / NO FINGER on top.
"""
import argparse
import csv
import datetime
import math
import os
import struct
import subprocess
import threading
import time
import wave

from pi_ppg_receiver import (PPGLink, SAMPLE_RATE_HZ, SAMPLES_PER_PIXEL, Y_MIN, Y_MAX,
                             draw_frame, open_oled)

AUDIO_DEVICE = "hw:CARD=sndrpihifiberry"
OLED_FRAME_S = 0.1
BEEP_DIR = os.path.expanduser("~/.cache/ppg_beeps")
MIN_FINGER_FRACTION = 0.9   # warn if a live take has the finger flag off more than this


def beep_file(name, tones):
    """Write a short beep WAV once and return its path. tones = [(Hz or None, seconds)]."""
    path = os.path.join(BEEP_DIR, name + ".wav")
    if os.path.exists(path):
        return path
    os.makedirs(BEEP_DIR, exist_ok=True)
    rate, frames = 48000, []
    for hz, dur in tones:
        n = int(rate * dur)
        for i in range(n):
            env = min(1, i / 240, (n - i) / 240)   # 5 ms fade in and out, no clicks
            v = 0.6 * env * math.sin(2 * math.pi * hz * i / rate) if hz else 0.0
            frames.append(struct.pack("<hh", round(v * 32767), round(v * 32767)))
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(frames))
    return path


def play(path, enabled):
    if not enabled:
        return
    try:
        subprocess.Popen(["aplay", "-q", "-D", AUDIO_DEVICE, path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass   # no aplay or no DAC: recording still works


class OledView:
    """Keeps the OLED showing the live trace plus REC progress and finger state."""

    def __init__(self, link, y_min, y_max, invert, status_fn=None):
        self.link = link
        self.y_min, self.y_max, self.invert = y_min, y_max, invert
        self.progress = None   # (seconds done, seconds total) while recording
        self.status_fn = status_fn   # optional: returns the top line (pulseprint.py uses this)
        self.oled = open_oled()
        self.running = self.oled is not None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        if self.running:
            self.thread.start()

    def stop(self):
        self.running = False
        if self.oled is not None:
            self.thread.join(timeout=1.0)
            try:
                self.oled.clear()
            except OSError:
                pass

    def _status(self):
        if not self.link.link_alive():
            return "NO SIGNAL"
        if self.status_fn:
            return self.status_fn()
        finger = "FINGER" if self.link.finger else "NO FINGER"
        if self.progress:
            done, total = self.progress
            return f"REC {done:2.0f}/{total:.0f}s {finger}"
        return f"READY {finger}"

    def _run(self):
        seconds = 128 * SAMPLES_PER_PIXEL / SAMPLE_RATE_HZ
        while self.running:
            rows = self.link.window(seconds) if self.link.link_alive() else []
            try:
                self.oled.show_image(draw_frame(rows, self._status(), self.y_min,
                                                self.y_max, self.invert, always=True))
            except OSError as e:
                print(f"\n  OLED: write failed ({e})")
            time.sleep(OLED_FRAME_S)


def next_session(out_dir, prefix):
    """Session numbers count up per label + subject (+ spoof type)."""
    taken = [f for f in os.listdir(out_dir) if f.startswith(prefix + "_s")]
    return len(taken) + 1


def record_take(link, seconds, view=None):
    """Wait for `seconds` of new samples and return them with the stats for this take."""
    wanted = int(seconds * SAMPLE_RATE_HZ)
    before = link.stats()
    with link.lock:
        start = link.next_index
    deadline = time.monotonic() + seconds + 5
    while time.monotonic() < deadline:
        with link.lock:
            got = link.next_index - start
        done = got / SAMPLE_RATE_HZ
        if view:
            view.progress = (done, seconds)
        print(f"\r  recording {done:4.1f} / {seconds:.0f} s", end="", flush=True)
        if got >= wanted:
            break
        time.sleep(0.2)
    if view:
        view.progress = None
    print()
    rows = [r for r in link.window(seconds + 5) if start <= r[0] < start + wanted]
    after = link.stats()
    delta = {k: after[k] - before[k] for k in after}
    return rows, delta


def save_take(path, rows, meta):
    with open(path, "w", newline="") as f:
        for key, value in meta.items():
            f.write(f"# {key}={value}\n")
        writer = csv.writer(f)
        writer.writerow(["sample_index", "t_s", "adc", "finger"])
        first = rows[0][0]
        for index, adc, finger in rows:
            adc_text = "" if math.isnan(adc) else int(adc)   # empty cell = lost sample
            writer.writerow([index, f"{(index - first) / SAMPLE_RATE_HZ:.3f}", adc_text, int(finger)])


def summarize(rows, label, delta):
    """Print a one-line quality check and return a list of warnings."""
    good = [r[1] for r in rows if not math.isnan(r[1])]
    finger = sum(r[2] for r in rows) / len(rows)
    swing = max(good) - min(good) if good else 0
    print(f"  {len(rows)} samples | lost {delta['lost']} | finger on {finger:.0%} | "
          f"ADC {min(good) if good else 0}-{max(good) if good else 0} (pk-pk {swing})")
    warnings = []
    if delta["restarts"]:
        warnings.append("the ESP32 restarted during this take")
    if delta["lost"] > 0.01 * len(rows):
        warnings.append(f"{delta['lost']} samples lost")
    if label == "live" and finger < MIN_FINGER_FRACTION:
        warnings.append(f"finger flag was on only {finger:.0%} of the take")
    if good and (min(good) <= 0 or max(good) >= 4095):
        warnings.append("signal hit the ADC limit (0 or 4095), clipped")
    return warnings


def main():
    parser = argparse.ArgumentParser(description="Record labeled PPG takes")
    parser.add_argument("--label", required=True, choices=["live", "spoof"])
    parser.add_argument("--subject", required=True,
                        help="person ID for live takes (p01, p02, ...), anything for spoofs")
    parser.add_argument("--spoof-type", default="",
                        help="silicone, gelatin, printed, empty, object, ...")
    parser.add_argument("--finger", default="", help="optional: which finger, e.g. R-index")
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--out-dir", default=os.path.expanduser("~/ppg_data/raw"))
    parser.add_argument("--port", default="/dev/serial0")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--no-oled", action="store_true")
    parser.add_argument("--ymin", type=int, default=Y_MIN, help="OLED bottom, ADC counts")
    parser.add_argument("--ymax", type=int, default=Y_MAX, help="OLED top, ADC counts")
    parser.add_argument("--invert", action="store_true", help="flip the OLED trace")
    args = parser.parse_args()
    if args.label == "spoof" and not args.spoof_type:
        parser.error("--spoof-type is required for spoof takes")
    if args.ymax <= args.ymin:
        parser.error("--ymax must be greater than --ymin")

    os.makedirs(args.out_dir, exist_ok=True)
    start_beep = beep_file("start", [(1320, 0.15)])
    end_beep = beep_file("end", [(660, 0.12), (None, 0.06), (660, 0.12)])

    link = PPGLink(args.port, history_s=int(args.seconds) + 15)
    link.start()
    print("Waiting for the ESP32...", end="", flush=True)
    for _ in range(50):
        if link.link_alive():
            break
        time.sleep(0.1)
    if not link.link_alive():
        print("\nNO DATA: check the ESP32, TX/RX and ground, and that "
              "pi_ppg_receiver.py isn't already running.")
        link.stop()
        return
    print(" connected.")
    view = None
    if not args.no_oled:
        view = OledView(link, args.ymin, args.ymax, args.invert)
        view.start()

    name_parts = [args.label, args.subject] + ([args.spoof_type] if args.spoof_type else [])
    prefix = "_".join(p.replace("_", "-").replace(" ", "-") for p in name_parts)
    saved = 0
    try:
        while True:
            session = next_session(args.out_dir, prefix)
            reply = input(f"\n[{prefix} take {session}] Place it on the sensor, "
                          f"Enter to record {args.seconds:.0f} s (q to quit): ")
            if reply.strip().lower() == "q":
                break
            play(start_beep, not args.no_sound)
            started = datetime.datetime.now()
            rows, delta = record_take(link, args.seconds, view)
            play(end_beep, not args.no_sound)
            if not rows:
                print("  no samples received, not saved")
                continue

            warnings = summarize(rows, args.label, delta)
            for w in warnings:
                print(f"  WARNING: {w}")
            if warnings and input("  Keep this take anyway? [y/N] ").strip().lower() != "y":
                print("  discarded")
                continue

            path = os.path.join(args.out_dir, f"{prefix}_s{session:02d}_{started:%Y%m%d-%H%M%S}.csv")
            save_take(path, rows, {
                "label": args.label,
                "subject": args.subject,
                "spoof_type": args.spoof_type,
                "finger": args.finger,
                "session": session,
                "start_time": started.isoformat(timespec="seconds"),
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "samples": len(rows),
                "lost_samples": delta["lost"],
                "crc_errors": delta["crc_errors"],
            })
            saved += 1
            print(f"  saved {path}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if view:
            view.stop()
        link.stop()
    print(f"Done: {saved} take(s) saved in {args.out_dir}")


if __name__ == "__main__":
    main()
