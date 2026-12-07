#!/usr/bin/env python3
"""Show text on the SSD1306 128x64 OLED from the Pi Zero 2 W.

Command line (on the Pi):
    python3 oled_text.py "Hello"                 # one line, auto-sized to fit
    python3 oled_text.py "Liveness" "LIVE"       # one argument per line
    python3 oled_text.py --size 12 "small text"  # cap the font size
    python3 oled_text.py --clear                 # blank the screen

From other code (e.g. the liveness loop):
    from oled_text import OLED
    oled = OLED()
    oled.show_text("LIVE")

Wiring and I2C setup: see i2c_test.py. Needs python3-smbus2 and python3-pil.
"""
import argparse

from PIL import Image, ImageDraw, ImageFont
from smbus2 import SMBus

WIDTH, HEIGHT = 128, 64
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Standard SSD1306 128x64 init sequence (same as i2c_test.py).
INIT = [
    0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14,
    0x20, 0x00, 0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1,
    0xDB, 0x40, 0xA4, 0xA6, 0xAF,
]


class OLED:
    def __init__(self, bus=1, addr=0x3C):
        self.bus = SMBus(bus)
        self.addr = addr
        for cmd in INIT:
            self._cmd(cmd)

    def _cmd(self, cmd):
        self.bus.write_byte_data(self.addr, 0x00, cmd)

    def show_image(self, image):
        """Send a 128x64 PIL image (any mode; non-black pixels light up)."""
        px = image.convert("1").load()
        buf = bytearray(WIDTH * HEIGHT // 8)
        # Same layout as draw_pixel() in firmware/FP_Board1/main/main.c:
        # one byte = 8 vertical pixels in a page (8 rows), LSB on top.
        for page in range(HEIGHT // 8):
            for x in range(WIDTH):
                byte = 0
                for bit in range(8):
                    if px[x, page * 8 + bit]:
                        byte |= 1 << bit
                buf[x + page * WIDTH] = byte

        for cmd in (0x21, 0, WIDTH - 1, 0x22, 0, HEIGHT // 8 - 1):
            self._cmd(cmd)
        # 0x40 = "pixel data follows"; SMBus block writes max out at 32 bytes.
        for i in range(0, len(buf), 32):
            self.bus.write_i2c_block_data(self.addr, 0x40, list(buf[i:i + 32]))

    def show_text(self, *lines, max_size=32):
        """Draw lines of text centered on the screen, using the largest font
        size (up to max_size) at which every line fits."""
        lines = [str(line) for line in lines if str(line)] or [""]
        image = Image.new("1", (WIDTH, HEIGHT), 0)
        draw = ImageDraw.Draw(image)

        for size in range(max_size, 5, -1):
            font = ImageFont.truetype(FONT_PATH, size)
            boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
            line_h = max(b[3] - b[1] for b in boxes)
            gap = max(1, size // 6)
            total_h = line_h * len(lines) + gap * (len(lines) - 1)
            if total_h <= HEIGHT and all(b[2] - b[0] <= WIDTH for b in boxes):
                break

        y = (HEIGHT - total_h) // 2
        for line, box in zip(lines, boxes):
            x = (WIDTH - (box[2] - box[0])) // 2 - box[0]
            draw.text((x, y - box[1]), line, font=font, fill=1)
            y += line_h + gap

        self.show_image(image)

    def clear(self):
        self.show_image(Image.new("1", (WIDTH, HEIGHT), 0))


def main():
    parser = argparse.ArgumentParser(description="Show text on the SSD1306 OLED.")
    parser.add_argument("lines", nargs="*", help="text to show, one argument per line")
    parser.add_argument("--size", type=int, default=32, help="maximum font size (default 32)")
    parser.add_argument("--clear", action="store_true", help="blank the screen")
    args = parser.parse_args()

    oled = OLED()
    if args.clear or not args.lines:
        oled.clear()
    else:
        oled.show_text(*args.lines, max_size=args.size)


if __name__ == "__main__":
    main()
