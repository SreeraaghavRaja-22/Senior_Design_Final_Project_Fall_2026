# Analysis Board (Board 2: Raspberry Pi Zero 2 W)

The analysis board receives PPG data from the ESP32 (Board 1), runs the liveness
model, and shows the result on the OLED with a sound through the DAC.

```
ESP32 (Board 1)  --UART 115200-->  Pi Zero 2 W (Board 2)  -->  OLED (I2C) + DAC (I2S)
fingerprint + PPG ADC              pulseprint.py + liveness model
```

> [!IMPORTANT]
> **Always shut the Pi down before unplugging it.**
>
> ```
> ssh -t faker@100.100.123.4 'sudo shutdown -h now'
> ```
>
> Wait until the green LED stops flashing (about 10 s), then pull the power.
>
> Pulling the power while the Pi is running can corrupt its network files. On
> Nov 24, 2026 this left a broken file in `/etc/netplan/`, and the Pi stopped
> joining Wi-Fi on boot even though the hotspot and password were correct. See
> [Wi-Fi won't connect](#wi-fi-wont-connect) for how it was fixed.

## Connecting to the Pi

| | |
|---|---|
| SSH | `ssh faker@100.100.123.4` (Tailscale IP; `faker.local` does not resolve from the Mac) |
| Tailscale | Must be on, on both the Mac and the Pi. The first SSH in a while may print a login link to approve. |
| Wi-Fi | Phone hotspot `Aeetes`, which must be on 2.4 GHz (iPhone: Personal Hotspot → Maximize Compatibility). The Zero 2 W can't see 5 GHz. |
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
| 1 | session flag (1 while the ESP32 runs a verify session; PulsePrint starts a check when it turns on) |
| 2 × N | ADC samples (uint16, little-endian, 0-4095) |
| 2 | CRC-16/CCITT (init `0xFFFF`) over type through payload, little-endian |

PPG frames are sent all the time (10 samples every 50 ms), even when idle.
Samples are raw ADC counts at 200 Hz, the same as the Nov 5 training recordings,
so the model works unchanged.

The ESP32 also sends type `0x02` event frames with an ASCII payload (`BOOT`,
`SESSION,<sid>`, `FP,<sid>,<id>`, `END,<sid>,<n>`, `ENROLL,<id>`, `CLEARED`). The Pi
ignores these for now.

The Pi reads the `SESSION` and `FP,<sid>,<id>` events to get the fingerprint result.

After each check, PulsePrint sends one ASCII line back to the ESP32:
`RESULT,LIVE,0.93`, `RESULT,SPOOF,0.12` or `RESULT,RETRY`. The ESP32 combines it
with its fingerprint match and shows GRANTED / DENIED / SPOOF! / RETRY on its own OLED.

Timing: the ESP32 waits for the reply until 12 s after a scan starts
(`PPG_WINDOW_S` 9 + `ML_REPLY_TIMEOUT_MS` 3 s). The Pi replies 7.5-10.5 s in
(1-4 s settle + 6 s record + model). If you raise `--check-seconds` or
`SETTLE_MAX_S`, raise `PPG_WINDOW_S` on the ESP32 by the same amount.

ESP32 firmware: [`firmware/board1_pulseprint/board1_pulseprint.ino`](../firmware/board1_pulseprint/board1_pulseprint.ino)
(Arduino IDE, board "ESP32S3 Dev Module"). ESP32 TX GPIO 47 → Pi pin 10,
ESP32 RX GPIO 21 ← Pi pin 8.

If the ESP32 sends plain text instead (for example `0` / `1` from the Batch 1
finger-detect test, or `PPG,...` lines from the earlier Board 1 sketch),
PulsePrint prints `NO DATA` and restarts every 15 s.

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
   keyboard, so Enter does nothing). The OLED shows `HOLD STILL...` while the Pi
   waits for the finger-placement swing to pass: until the signal hasn't hit
   0 or 4095 for 0.5 s (at least 1 s, at most 4 s). Then it records 6 s of PPG.
   The whole check takes about 8-11 s.
3. The result shows on the OLED for 3 s. Only GRANTED plays the chime; everything
   else plays error tones:
   - `GRANTED 72bpm`: live pulse and a matched fingerprint
   - `DENIED: unknown print`: live pulse, but the fingerprint didn't match
     (or no fingerprint result arrived)
   - `LIVE 72bpm (no FP)`: Enter-key test from a terminal, no fingerprint
   - `SPOOF p=0.08`: the model says no pulse
   - `SPOOF unsteady 41`: heart rate jumped around (spread ≥ 20 bpm)
   - `SPOOF clipped`: signal still hit 0 or 4095 during the recording; finger
     moved, too much pressure, or gain too high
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
| SSH times out | Tailscale is off on the Mac (`tailscale status`), or the Pi isn't on Wi-Fi (see [Wi-Fi won't connect](#wi-fi-wont-connect)) |
| `NO DATA` | ESP32 not running the PPG frame firmware, wiring, or another script has the port |
| UART shows `0` / `1` text | ESP32 is running the Batch 1 finger-detect test, not the PPG firmware |
| `SPOOF clipped` with a real finger | Pressing too hard, or amplifier gain too high |
| OLED blank | `python3 i2c_test.py` should find `0x3C`; check SDA/SCL and 3.3 V |

## Wi-Fi won't connect

Check these in order:

1. **Is the hotspot visible and on 2.4 GHz?** Hold Option and click the Mac's Wi-Fi
   icon, then hover over `Aeetes`: the channel must be 1-13. Keep the phone's hotspot
   screen open while the Pi boots.
2. **Is the SD card's Wi-Fi config right?** Put the card in the Mac and open
   `bootfs/network-config`. It must list `Aeetes` with the right password. Nothing in
   `config.txt` or `cmdline.txt` should disable Wi-Fi (`cmdline.txt` should include
   `cfg80211.ieee80211_regdom=US`).
3. **Are the Pi's network files broken?** This was the cause on Nov 24, 2026. Once you
   can reach the Pi again:
   ```
   ssh -t faker@100.100.123.4 'sudo netplan generate && echo NETPLAN OK'
   ```
   Anything other than `NETPLAN OK` means a file in `/etc/netplan/` is broken, and
   none of the network settings (Wi-Fi included) get applied at boot.

**If you can't reach the Pi at all** (broken network files, Wi-Fi never comes up),
make the Pi rebuild its network setup from the SD card:

1. Put the card in the Mac.
2. Change the setup ID to a new value in **both** `bootfs/meta-data`
   (`instance-id: ...`) and `bootfs/cmdline.txt` (`ds=nocloud;i=...`). The two must
   match. For example, add `-2` to the end.
3. Boot the Pi with the hotspot on and wait 3-5 minutes.

On the next boot the Pi re-runs its first-boot setup (`user-data` and
`network-config`), which rewrites the network files. It also reapplies the login
password and SSH settings, and rewrites the Raspberry Pi Connect key, so
Raspberry Pi Connect may need signing in again. Code, services and data are not touched.

Current setup ID: `rpi-imager-1792743987236-wifi-debug`. The earlier ones were
`rpi-imager-1792743987236` (original) and `...-wifi-fix` (Oct 23).

## Known issues

- **Flat signal can pass as LIVE.** The heart-rate search runs from 40 to 180 bpm.
  A signal with no pulse often settles at exactly 40 bpm in every window, which
  looks "steady", so the steadiness check doesn't catch it. Treat any LIVE at
  ~40 bpm as suspect. Fix to add: reject checks whose heart rate sits at the 40 bpm limit.
- **Small training set.** The model was trained on 10 takes from 2 people. Duct
  tape was the hardest fake. Expect wrong answers with new people or new fakes.
