#!/usr/bin/env python3
"""PulsePrint - UART link test with a live PPG trace on the OLED (Pi Zero 2 W).

The ESP32 sends one line per sample, about 50 a second:
    <ir_value>,<finger>      e.g. "50231,1"
The Pi scrolls the waveform across the SSD1306 OLED, shows FINGER ON/OFF above
it, and sends "hello from Pi" back once a second (shows in the ESP32 monitor).

Install: sudo apt install python3-serial python3-smbus2 python3-pil
Run:     python3 pi_link_test.py   (keep oled_text.py in the same folder)
"""
import time
from collections import deque

import serial
from PIL import Image, ImageDraw, ImageFont

try:
    from oled_text import OLED, WIDTH, HEIGHT
except ImportError:
    OLED = None
    WIDTH, HEIGHT = 128, 64

PORT = "/dev/serial0"
BAUD = 115200
FRAME_TIME = 0.1        # redraw the OLED about 10 times a second
NO_SIGNAL_AFTER = 3.0   # seconds without a good line before showing NO SIGNAL
INVERT = True           # raw IR dips on each heartbeat; flip so beats point up
MIN_SPAN = 50           # don't stretch tiny noise to full screen height
WAVE_TOP = 13           # rows above this hold the status line

FONT = ImageFont.load_default()


def open_oled():
    if OLED is None:
        print("OLED: oled_text.py not found next to this script, printing only")
        return None
    try:
        return OLED()
    except OSError as e:
        print(f"OLED: not responding ({e}), printing only")
        return None


def draw_frame(samples, status):
    """Status text on top, the last WIDTH samples as a line graph below."""
    image = Image.new("1", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(image)
    draw.text((0, 0), status, font=FONT, fill=1)

    if status != "FINGER ON":
        draw.text((10, 34), "place finger", font=FONT, fill=1)
    elif len(samples) >= 2:
        lo, hi = min(samples), max(samples)
        span = max(hi - lo, MIN_SPAN)
        mid = (hi + lo) / 2
        height = HEIGHT - 1 - WAVE_TOP
        x0 = WIDTH - len(samples)          # newest sample at the right edge
        points = []
        for i, value in enumerate(samples):
            frac = (value - mid) / span + 0.5   # 0 = bottom, 1 = top
            if INVERT:
                frac = 1 - frac
            points.append((x0 + i, WAVE_TOP + height - round(frac * height)))
        draw.line(points, fill=1)
    return image


def parse(text):
    """'50231,1' -> (50231, 1); anything else -> None."""
    parts = text.split(",")
    if len(parts) != 2 or parts[1] not in ("0", "1"):
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def main():
    link = serial.Serial(PORT, BAUD, timeout=0.02)
    oled = open_oled()
    print(f"Listening on {PORT} at {BAUD} baud. Ctrl+C to stop.")

    samples = deque(maxlen=WIDTH)
    finger = None
    good = bad = 0
    rate_count = 0
    now = time.monotonic()
    last_good = last_frame = last_rate = now
    last_ping = 0.0

    try:
        while True:
            raw = link.readline()
            now = time.monotonic()
            if raw:
                sample = parse(raw.decode("ascii", errors="replace").strip())
                if sample is None:
                    bad += 1
                    print(f"Unexpected data: {raw!r}")
                else:
                    value, f = sample
                    good += 1
                    rate_count += 1
                    last_good = now
                    if f != finger:
                        finger = f
                        samples.clear()   # don't mix finger-off values into the scale
                        print("FINGER ON" if f else "FINGER OFF",
                              f"(good lines: {good}, bad lines: {bad})")
                    samples.append(value)

            if now - last_rate >= 2.0:
                print(f"  {rate_count / (now - last_rate):.0f} samples/s, last value "
                      f"{samples[-1] if samples else '-'}")
                rate_count = 0
                last_rate = now

            if oled is not None and now - last_frame >= FRAME_TIME:
                last_frame = now
                if now - last_good >= NO_SIGNAL_AFTER:
                    status = "NO SIGNAL"
                    samples.clear()
                else:
                    status = "FINGER ON" if finger else "NO FINGER"
                try:
                    oled.show_image(draw_frame(samples, status))
                except OSError as e:
                    print(f"OLED: write failed ({e})")

            if now - last_ping >= 1.0:
                link.write(b"hello from Pi\n")
                last_ping = now
    except KeyboardInterrupt:
        print("\nStopped.")
        if oled is not None:
            try:
                oled.clear()
            except OSError:
                pass


if __name__ == "__main__":
    main()
