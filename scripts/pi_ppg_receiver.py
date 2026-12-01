#!/usr/bin/env python3
"""PulsePrint - Batch 2 PPG receiver for the Raspberry Pi Zero 2 W.

Receives framed PPG samples from the ESP32 over UART and scrolls the waveform
across the SSD1306 OLED, with FINGER ON / NO FINGER / NO SIGNAL above it.

Install: sudo apt install python3-serial python3-smbus2 python3-pil
Run:     python3 pi_ppg_receiver.py            (keep oled_text.py in the same folder)
Save:    python3 pi_ppg_receiver.py --log finger01.csv
Options: --ymin/--ymax  fixed OLED range in ADC counts (default 0-4095, no autoscale)
         --invert   flip the trace if beats point down
         --no-oled  print only

To use it from the ML code:
    from pi_ppg_receiver import PPGLink
    link = PPGLink()
    link.start()
    rows = link.window(8.0)   # last 8 s as (sample_index, adc, finger)
                              # adc is NaN for any sample that was lost
"""
import argparse
import binascii
import collections
import csv
import math
import struct
import threading
import time

import serial

SAMPLE_RATE_HZ = 200
SYNC = b"\xAA\x55"
TYPE_PPG = 0x01
TYPE_EVENT = 0x02   # ASCII payload: BOOT, SESSION,<sid>, FP,<sid>,<id>, END,... (see firmware/)
MAX_PAYLOAD = 64
HEADER_LEN = 5   # sync (2), type, seq, len
CRC_LEN = 2
PPG_HEADER_LEN = 5   # first sample index (uint32) + finger (uint8)
LINK_TIMEOUT_S = 0.5

# OLED trace
FRAME_TIME = 0.1        # redraw about 10 times a second
SAMPLES_PER_PIXEL = 5   # 128 px x 5 samples = 3.2 s on screen at 200 Hz
Y_MIN, Y_MAX = 0, 4095  # fixed vertical range in ADC counts (12-bit full scale)
WAVE_TOP = 13           # rows above this hold the status line


class FrameParser:
    """Pulls valid frames out of a raw byte stream, recovering from bad bytes."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0
        self.skipped_bytes = 0

    def _discard(self, count):
        del self.buf[:count]
        self.skipped_bytes += count

    def feed(self, data):
        self.buf.extend(data)
        frames = []
        while True:
            start = self.buf.find(SYNC)
            if start < 0:
                # Keep a trailing 0xAA: it may be half of the next sync pair
                keep = 1 if self.buf.endswith(SYNC[:1]) else 0
                self._discard(len(self.buf) - keep)
                return frames
            if start:
                self._discard(start)
            if len(self.buf) < HEADER_LEN:
                return frames

            length = self.buf[4]
            if length > MAX_PAYLOAD:
                self._discard(1)   # false sync: payload bytes can look like AA 55
                continue

            total = HEADER_LEN + length + CRC_LEN
            if len(self.buf) < total:
                return frames

            body_end = HEADER_LEN + length
            body = bytes(self.buf[2:body_end])
            received = self.buf[body_end] | (self.buf[body_end + 1] << 8)
            if binascii.crc_hqx(body, 0xFFFF) != received:
                self.crc_errors += 1
                self._discard(1)   # rescan from the next byte
                continue

            frames.append((self.buf[2], self.buf[3], bytes(self.buf[HEADER_LEN:body_end])))
            del self.buf[:total]


class PPGLink:
    """Reads the UART in the background and keeps the latest samples in memory."""

    def __init__(self, port="/dev/serial0", baud=115200, history_s=30, log_path=None):
        self.port = serial.Serial(port, baud, timeout=0.1)
        self.parser = FrameParser()
        self.lock = threading.Lock()
        self.rows = collections.deque(maxlen=history_s * SAMPLE_RATE_HZ)
        self.next_index = None
        self.finger = False
        self.fp_result = None      # (session_id, fp_id) from the latest "FP,<sid>,<id>" event
        self.events = 0            # EVENT frames received (for stats/debug)
        self.samples_received = 0
        self.samples_lost = 0
        self.restarts = 0
        self.bad_frames = 0
        self.last_error = None
        self.last_frame_time = None
        self.running = False
        self.thread = None
        self.log_file = None
        self.log = None
        if log_path:
            self.log_file = open(log_path, "w", newline="")
            self.log = csv.writer(self.log_file)
            self.log.writerow(["sample_index", "t_s", "adc", "finger"])

    def start(self):
        self.port.reset_input_buffer()
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        self.port.close()
        if self.log_file:
            self.log_file.close()

    def send_line(self, text):
        """Send one ASCII line to the ESP32, e.g. "RESULT,LIVE,0.93"."""
        try:
            self.port.write((text + "\n").encode("ascii"))
        except (serial.SerialException, OSError) as e:
            self.last_error = str(e)

    def link_alive(self):
        last = self.last_frame_time
        return last is not None and time.monotonic() - last < LINK_TIMEOUT_S

    def window(self, seconds):
        count = int(seconds * SAMPLE_RATE_HZ)
        with self.lock:
            return list(self.rows)[-count:]

    def stats(self):
        with self.lock:
            return {
                "received": self.samples_received,
                "lost": self.samples_lost,
                "restarts": self.restarts,
                "bad_frames": self.bad_frames,
                "crc_errors": self.parser.crc_errors,
                "skipped_bytes": self.parser.skipped_bytes,
            }

    def _reader(self):
        while self.running:
            try:
                data = self.port.read(max(1, self.port.in_waiting))
            except (serial.SerialException, OSError) as e:
                # Keep the thread alive so the link can recover; main() reports it
                self.last_error = str(e)
                time.sleep(0.5)
                continue
            if not data:
                continue
            with self.lock:
                frames = self.parser.feed(data)
                for frame_type, _seq, payload in frames:
                    if frame_type == TYPE_PPG:
                        self._handle_ppg(payload)
                    elif frame_type == TYPE_EVENT:
                        self._handle_event(payload)

    def _handle_event(self, payload):
        """ASCII events from the ESP32: BOOT, SESSION,<sid>, FP,<sid>,<id>, END, ..."""
        self.events += 1
        parts = payload.decode("ascii", "replace").split(",")
        try:
            if parts[0] == "SESSION":
                # New scan: forget the old result. Not cleared when the Pi's check
                # starts, because the FP event can arrive just before that.
                self.fp_result = None
            elif parts[0] == "FP" and len(parts) == 3:
                self.fp_result = (int(parts[1]), int(parts[2]))
        except ValueError:
            self.bad_frames += 1   # malformed text; don't let it kill the reader thread

    def _handle_ppg(self, payload):
        # A frame can pass the CRC and still be the wrong shape (firmware bug);
        # skip it instead of letting struct.error kill the reader thread
        if len(payload) < PPG_HEADER_LEN or (len(payload) - PPG_HEADER_LEN) % 2:
            self.bad_frames += 1
            return
        count = (len(payload) - PPG_HEADER_LEN) // 2
        values = struct.unpack(f"<IB{count}H", payload)
        first, finger, samples = values[0], bool(values[1]), values[2:]

        if self.next_index is not None:
            if first < self.next_index:
                # Sample numbers went backwards, so the ESP32 rebooted. Drop the
                # old samples so a window never mixes two runs.
                self.restarts += 1
                self.rows.clear()
            elif first > self.next_index:
                missing = first - self.next_index
                self.samples_lost += missing
                # NaN holds the place of lost samples so the timing stays true
                for i in range(min(missing, self.rows.maxlen)):
                    index = first - min(missing, self.rows.maxlen) + i
                    self.rows.append((index, math.nan, finger))

        for offset, adc in enumerate(samples):
            index = first + offset
            self.rows.append((index, adc, finger))
            if self.log:
                self.log.writerow([index, f"{index / SAMPLE_RATE_HZ:.3f}", adc, int(finger)])

        self.next_index = first + count
        self.finger = finger
        self.samples_received += count
        self.last_frame_time = time.monotonic()
        if self.log_file:
            self.log_file.flush()


def trace_points(rows, width, top, bottom, y_min, y_max, invert):
    """Turn samples into OLED pixel columns, newest at the right edge.

    Each column is the average of SAMPLES_PER_PIXEL samples. Returns a list of
    runs of (x, y) points; a lost sample (NaN) breaks the line between runs.
    """
    columns = []
    for start in range(len(rows) % SAMPLES_PER_PIXEL, len(rows), SAMPLES_PER_PIXEL):
        group = [r[1] for r in rows[start:start + SAMPLES_PER_PIXEL]]
        columns.append(None if any(math.isnan(v) for v in group)
                       else sum(group) / len(group))
    columns = columns[-width:]

    if sum(c is not None for c in columns) < 2:
        return []
    height = bottom - top
    x0 = width - len(columns)

    runs, run = [], []
    for i, value in enumerate(columns):
        if value is None:
            if run:
                runs.append(run)
            run = []
            continue
        # Fixed scale: y_min sits on the bottom row, y_max on the top row
        frac = (value - y_min) / (y_max - y_min)   # 0 = bottom, 1 = top
        frac = min(max(frac, 0.0), 1.0)            # off-scale values ride the edge
        if invert:
            frac = 1 - frac
        run.append((x0 + i, top + height - round(frac * height)))
    if run:
        runs.append(run)
    return runs


def draw_frame(rows, status, y_min, y_max, invert, always=False):
    """Status text on top, trace below. The trace is only drawn while the status
    says FINGER ON, unless always=True (used by collect_ppg.py for spoof takes)."""
    from PIL import Image, ImageDraw, ImageFont
    from oled_text import WIDTH, HEIGHT

    image = Image.new("1", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(image)
    draw.text((0, 0), status, font=ImageFont.load_default(), fill=1)
    if not always and not status.startswith("FINGER ON"):
        draw.text((10, 34), "place finger", fill=1)
        return image
    for run in trace_points(rows, WIDTH, WAVE_TOP, HEIGHT - 1, y_min, y_max, invert):
        if len(run) == 1:
            draw.point(run, fill=1)
        else:
            draw.line(run, fill=1)
    return image


def open_oled():
    try:
        from oled_text import OLED
    except ImportError as e:
        print(f"OLED: can't load oled_text.py ({e}), printing only")
        return None
    try:
        return OLED()
    except OSError as e:
        print(f"OLED: not responding ({e}), printing only")
        return None


def main():
    parser = argparse.ArgumentParser(description="Receive the PulsePrint PPG stream")
    parser.add_argument("--port", default="/dev/serial0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--log", help="save samples to this CSV file")
    parser.add_argument("--invert", action="store_true", help="flip the OLED trace")
    parser.add_argument("--ymin", type=int, default=Y_MIN,
                        help=f"ADC value at the bottom of the OLED (default {Y_MIN})")
    parser.add_argument("--ymax", type=int, default=Y_MAX,
                        help=f"ADC value at the top of the OLED (default {Y_MAX})")
    parser.add_argument("--no-oled", action="store_true", help="print only")
    parser.add_argument("--always", action="store_true",
                        help="draw the trace even when no finger is detected")
    args = parser.parse_args()
    if args.ymax <= args.ymin:
        parser.error("--ymax must be greater than --ymin")

    oled = None if args.no_oled else open_oled()
    link = PPGLink(args.port, args.baud, log_path=args.log)
    link.start()
    print(f"Listening on {args.port} at {args.baud} baud. Ctrl+C to stop.")

    previous = 0
    rate = 0
    last_print = time.monotonic()
    trace_seconds = 128 * SAMPLES_PER_PIXEL / SAMPLE_RATE_HZ
    try:
        while True:
            time.sleep(FRAME_TIME)
            now = time.monotonic()
            alive = link.link_alive()

            if oled is not None:
                if not alive:
                    status = "NO SIGNAL"
                elif link.finger:
                    status = f"FINGER ON  {rate} Hz"
                else:
                    status = "NO FINGER"
                rows = link.window(trace_seconds) if alive else []
                try:
                    oled.show_image(draw_frame(rows, status, args.ymin, args.ymax,
                                               args.invert, always=args.always))
                except OSError as e:
                    print(f"OLED: write failed ({e})")

            if now - last_print < 1.0:
                continue
            stats = link.stats()
            rate = round((stats["received"] - previous) / (now - last_print))
            previous = stats["received"]
            last_print = now

            if not alive:
                hint = f"serial error: {link.last_error}" if link.last_error else \
                    "check TX/RX, ground, and that the ESP32 is running"
                print(f"NO DATA: {hint}")
                continue

            adc = [row[1] for row in link.window(1.0) if not math.isnan(row[1])]
            swing = max(adc) - min(adc) if adc else 0
            mean = sum(adc) / len(adc) if adc else 0
            print(f"{rate:3d} samples/s | ADC mean {mean:6.0f}  pk-pk {swing:5d} | "
                  f"finger {'ON ' if link.finger else 'OFF'} | "
                  f"lost {stats['lost']}  CRC errors {stats['crc_errors']}  "
                  f"bad frames {stats['bad_frames']}  restarts {stats['restarts']}")
    except KeyboardInterrupt:
        pass
    finally:
        link.stop()
        if oled is not None:
            try:
                oled.clear()
            except OSError:
                pass


if __name__ == "__main__":
    main()
