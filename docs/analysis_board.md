# Analysis Board (Board 2: Raspberry Pi Zero 2 W)

The analysis board receives PPG data from the ESP32 (Board 1), runs the liveness
model, and shows the result on the OLED with a sound through the DAC.

```
ESP32 (Board 1)  --UART 115200-->  Pi Zero 2 W (Board 2)  -->  OLED (I2C) + DAC (I2S)
fingerprint + PPG ADC              pulseprint.py + liveness model
```

## Connecting to the Pi

| | |
|---|---|
| SSH | `ssh faker@100.100.123.4` (Tailscale IP; `faker.local` does not resolve from the Mac) |
| Tailscale | Must be on, on both the Mac and the Pi. The first SSH in a while may print a login link to approve. |
| Repo on the Pi | `~/Senior_Design_Final_Project_Fall_2026`, on branch `claude/tender-heisenberg-4dygnz` |
| sudo | Asks for the Pi password. From the Mac, use `ssh -t faker@100.100.123.4 'sudo ...'`. |

The Pi's repo copy is a sparse checkout of `scripts/` only. `Data_Training/preprocess.py`,
`Data_Training/liveness.py` and `Data_Training/models/liveness_baseline.json` were copied
in by hand. If you retrain the model, copy the new `liveness_baseline.json` to the Pi.

## Hardware on the Pi

| Part | Connection | Notes |
|---|---|---|
| ESP32 link | ESP32 TX → Pi pin 10 (RX), ESP32 RX ← Pi pin 8 (TX), GND ↔ Pi pin 14 | `/dev/serial0` (ttyS0), 115200 baud |
| SSD1306 OLED 128x64 | VCC pin 1 (3.3 V), GND pin 6, SDA pin 3, SCL pin 5 | I2C bus 1, address `0x3C` |
| PCM5102A DAC | I2S | `dtoverlay=hifiberry-dac` and `dtparam=audio=off` in `/boot/firmware/config.txt`; ALSA card `sndrpihifiberry` |

## What the ESP32 must send

`pi_ppg_receiver.py` only understands binary frames, at 200 samples per second:

| Bytes | Field |
|---|---|
| 2 | sync `AA 55` |
| 1 | type (`0x01` = PPG) |
| 1 | sequence number |
| 1 | payload length (max 64) |
| 4 | index of the first sample (uint32, little-endian) |
| 1 | finger flag (1 = finger on the fingerprint sensor) |
| 2 × N | ADC samples (uint16, little-endian, 0-4095) |
| 2 | CRC-16/CCITT (init `0xFFFF`) over type through payload, little-endian |

If the ESP32 sends plain text instead (for example `0` / `1` from the Batch 1
finger-detect test), PulsePrint prints `NO DATA` and exits. The ESP32 PPG
firmware is not in this repo yet; add it under `firmware/` so it can't get lost.

## PulsePrint service (runs all the time)

PulsePrint runs as a systemd service: it starts at boot and restarts 5 s after it
stops (for example when the ESP32 is unplugged). The service file is
[`scripts/pulseprint.service`](../scripts/pulseprint.service).

Install or update it:

```
ssh -t faker@100.100.123.4 'sudo cp ~/Senior_Design_Final_Project_Fall_2026/scripts/pulseprint.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now pulseprint'
```

Everyday commands (on the Pi):

| Command | What it does |
|---|---|
| `journalctl -u pulseprint -f` | Watch live output |
| `systemctl status pulseprint` | Is it running? |
| `sudo systemctl stop pulseprint` | Stop it (needed before any other script that uses the serial port) |
| `sudo systemctl start pulseprint` | Start it again |
| `sudo systemctl restart pulseprint` | Restart after changing code or the model |
| `sudo systemctl disable pulseprint` | Stop it from starting at boot |

### How a check works

1. The OLED shows the live trace and `PLACE FINGER`.
2. Touching the fingerprint sensor starts a check (as a service there is no
   keyboard, so Enter does nothing). It waits 0.5 s, then records 6 s of PPG.
3. The result shows on the OLED for 3 s, with a chime (LIVE) or error tones (SPOOF):
   - `LIVE 72bpm p=0.97`
   - `SPOOF p=0.08`: the model says no pulse
   - `SPOOF unsteady 41`: heart rate jumped around (spread ≥ 20 bpm)
   - `SPOOF clipped`: signal hit 0 or 4095; too much pressure or gain
   - `RETRY: signal lost`: samples were lost or the ESP32 restarted

Every check is added to `~/ppg_data/attempts.csv`, and its raw samples are saved in
`~/ppg_data/checks/` to study wrong answers.

### Check length

Set by `--check-seconds` in the service file (minimum 5). Held-out results on the
Nov 5 recordings (10 takes, 2 people):

| Check length | Fakes accepted | Real fingers rejected |
|---|---|---|
| 8 s | 0 / 24 (0%) | 0 / 72 |
| **6 s (current)** | 2 / 40 (5%) | 0 / 120 |
| 5 s | 4 / 48 (8%) | 0 / 144 |

To change it: edit the file on the Pi, then
`sudo cp ... /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl restart pulseprint`.

## Running things by hand

All of these are run from `~/Senior_Design_Final_Project_Fall_2026/scripts`.
Stop the service first if the script uses the serial port.

| Task | Command | Uses serial port |
|---|---|---|
| OLED test pattern (and I2C scan) | `python3 i2c_test.py` | no |
| Show text on the OLED | `python3 oled_text.py "Line 1" "Line 2"` / `--clear` | no |
| Is PPG arriving, and is there a pulse? | `python3 ppg_check.py` | yes |
| Live trace on the OLED only | `python3 pi_ppg_receiver.py --always` | yes |
| Record training data | `python3 collect_ppg.py --label live --subject sree` | yes |
| Run PulsePrint in the terminal | `python3 pulseprint.py --check-seconds 6` | yes |
| DAC test tone | `~/dac_test/tone.sh <minutes>` | no |

Raw look at what is on the UART (useful when nothing works):

```
python3 -c "import serial,time; s=serial.Serial('/dev/serial0',115200,timeout=0.2); s.reset_input_buffer(); t=time.time(); b=b''
while time.time()-t<2: b+=s.read(4096)
print(len(b), 'bytes', 'PPG frames' if b'\xaa\x55' in b else 'no PPG frames', b[:40])"
```

## Data on the Pi

| Path | Contents |
|---|---|
| `~/ppg_data/raw/` | Training takes from `collect_ppg.py` (copied to `Data_Training/data/raw/` in the repo) |
| `~/ppg_data/checks/` | Raw samples of every PulsePrint check |
| `~/ppg_data/attempts.csv` | One line per check: time, verdict, reason, p(live), HR, spread |

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| SSH times out | Tailscale is off on the Mac (`tailscale status`) |
| `NO DATA` | ESP32 not running the PPG frame firmware, wiring, or another script has the port |
| UART shows `0` / `1` text | ESP32 is running the Batch 1 finger-detect test, not the PPG firmware |
| `SPOOF clipped` with a real finger | Pressing too hard, or amplifier gain too high |
| OLED blank | `python3 i2c_test.py` should find `0x3C`; check SDA/SCL and 3.3 V |

## Known issues

- **Flat signal can pass as LIVE.** The heart-rate search runs from 40 to 180 bpm.
  A signal with no pulse often settles at exactly 40 bpm in every window, which
  looks "steady", so the steadiness check doesn't catch it. Treat any LIVE at
  ~40 bpm as suspect. Fix to add: reject checks whose heart rate sits at the 40 bpm limit.
- **Small training set.** The model was trained on 10 takes from 2 people. Duct
  tape was the hardest fake. Expect wrong answers with new people or new fakes.
