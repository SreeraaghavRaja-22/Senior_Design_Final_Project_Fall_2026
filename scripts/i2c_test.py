#!/usr/bin/env python3
"""Quick I2C check for the Pi Zero 2 W: scan the bus, draw a test pattern on the
SSD1306 OLED, and read the MAX30102 part ID if one is connected.

Wiring: VCC -> pin 1 (3.3 V), GND -> pin 6, SDA -> pin 3, SCL -> pin 5.
Needs I2C enabled (sudo raspi-config nonint do_i2c 0) and python3-smbus2.

Run on the Pi:  python3 i2c_test.py
"""
import math

from smbus2 import SMBus

BUS = 1
OLED_ADDR = 0x3C
MAX30102_ADDR = 0x57
MAX30102_PART_ID_REG = 0xFF
MAX30102_PART_ID = 0x15

WIDTH, HEIGHT = 128, 64

# Standard SSD1306 128x64 init sequence (horizontal addressing, charge pump on).
OLED_INIT = [
    0xAE,              # display off
    0xD5, 0x80,        # clock divide
    0xA8, 0x3F,        # multiplex 64
    0xD3, 0x00,        # display offset 0
    0x40,              # start line 0
    0x8D, 0x14,        # charge pump on
    0x20, 0x00,        # horizontal addressing mode
    0xA1,              # segment remap
    0xC8,              # COM scan direction
    0xDA, 0x12,        # COM pins
    0x81, 0xCF,        # contrast
    0xD9, 0xF1,        # precharge
    0xDB, 0x40,        # VCOM detect
    0xA4,              # display follows RAM
    0xA6,              # normal (not inverted)
    0xAF,              # display on
]


def scan(bus):
    found = []
    for addr in range(0x03, 0x78):
        try:
            bus.read_byte(addr)
            found.append(addr)
        except OSError:
            pass
    return found


def oled_test(bus):
    for cmd in OLED_INIT:
        bus.write_byte_data(OLED_ADDR, 0x00, cmd)
    # Address the whole screen: columns 0-127, pages 0-7.
    for cmd in (0x21, 0, WIDTH - 1, 0x22, 0, HEIGHT // 8 - 1):
        bus.write_byte_data(OLED_ADDR, 0x00, cmd)

    # Same bit layout as draw_pixel() in firmware/FP_Board1/main/main.c.
    buf = bytearray(WIDTH * HEIGHT // 8)

    def draw_pixel(x, y):
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            buf[x + (y // 8) * WIDTH] |= 1 << (y % 8)

    for x in range(WIDTH):            # border
        draw_pixel(x, 0)
        draw_pixel(x, HEIGHT - 1)
    for y in range(HEIGHT):
        draw_pixel(0, y)
        draw_pixel(WIDTH - 1, y)
    for x in range(WIDTH):            # fake PPG-like wave
        y = int(32 - 20 * math.sin(2 * math.pi * x / 42) * math.exp(-((x % 42) / 30)))
        draw_pixel(x, y)

    # 0x40 = "pixel data follows"; SMBus block writes max out at 32 bytes.
    for i in range(0, len(buf), 32):
        bus.write_i2c_block_data(OLED_ADDR, 0x40, list(buf[i:i + 32]))


def main():
    with SMBus(BUS) as bus:
        found = scan(bus)
        print("I2C devices found:", ", ".join(f"0x{a:02X}" for a in found) or "none")

        if OLED_ADDR in found:
            oled_test(bus)
            print("OLED: test pattern sent (border + wave) -> check the screen")
        else:
            print("OLED: not found at 0x3C (check SDA/SCL and 3.3 V)")

        if MAX30102_ADDR in found:
            part = bus.read_byte_data(MAX30102_ADDR, MAX30102_PART_ID_REG)
            status = "OK" if part == MAX30102_PART_ID else "unexpected"
            print(f"MAX30102: part ID 0x{part:02X} ({status})")
        else:
            print("MAX30102: not connected (fine if the sensor is on the ESP32)")


if __name__ == "__main__":
    main()
