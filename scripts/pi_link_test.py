#!/usr/bin/env python3
"""PulsePrint - Batch 1 listener for the Raspberry Pi Zero 2 W.
Install: sudo apt install python3-serial
Run:     python3 pi_link_test.py
"""
import time
import serial

PORT = "/dev/serial0"
BAUD = 115200

link = serial.Serial(PORT, BAUD, timeout=0.1)
print(f"Listening on {PORT} at {BAUD} baud. Ctrl+C to stop.")

last_state = None
last_ping = 0.0
lines = 0
bad = 0

while True:
    raw = link.readline()
    if raw:
        text = raw.decode("ascii", errors="replace").strip()
        if text in ("0", "1"):
            lines += 1
            if text != last_state:
                last_state = text
                print("FINGER ON" if text == "1" else "FINGER OFF",
                      f"(good lines: {lines}, bad lines: {bad})")
        else:
            bad += 1
            print(f"Unexpected data: {raw!r}")

    # Tests the other direction: appears in the ESP32 Serial Monitor
    if time.monotonic() - last_ping >= 1.0:
        link.write(b"hello from Pi\n")
        last_ping = time.monotonic()
