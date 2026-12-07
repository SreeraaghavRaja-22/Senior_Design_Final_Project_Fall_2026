# PulsePrint: Fingerprint + PPG Liveness Scanner (Senior Design, Fall 2026)

A fingerprint scanner that also checks for a real heartbeat, so a fake finger
carrying a copied print is rejected.

```
 ESP32-S3 (Board 1)                 Raspberry Pi Zero 2 W (Board 2)
 fingerprint match + PPG  --UART-->  liveness model -> GRANTED / DENIED / SPOOF
 OLED, button             <--UART--  OLED, DAC + Class-AB amplifier (sounds)
```

## Repository layout

```
.
├── firmware/                    ESP32 code
│   ├── board1_pulseprint/       Board 1 main sketch (Arduino): fingerprint, PPG, OLED, link to Pi
│   ├── FP_Board1/               early ESP-IDF OLED test project
│   └── uart_link_test/          early ESP-IDF UART link test (pairs with scripts/pi_link_test.py)
│
├── scripts/                     Raspberry Pi code (the Pi runs it from this folder)
│   ├── pulseprint.py            main program: check -> verdict -> OLED, sound, reply to ESP32
│   ├── pulseprint.service       runs pulseprint.py at boot (systemd)
│   ├── pi_ppg_receiver.py       reads the ESP32's packets (PPGLink); live OLED trace mode
│   ├── collect_ppg.py           records labeled training data
│   ├── ppg_check.py             quick "is PPG arriving, is there a pulse?" check
│   ├── oled_text.py             OLED driver / show text
│   ├── i2c_test.py              I2C scan + OLED test pattern
│   ├── pi_link_test.py          early UART link test
│   └── setup_tailscale.sh       remote access setup
│
├── Data_Training/               liveness model (trained on a laptop, run on the Pi)
│   ├── data/raw/                labeled PPG recordings (data/excluded/ = rejected takes)
│   ├── preprocess.py            filtering, 3 s windows, features
│   ├── liveness.py              runs the logistic regression with numpy (used on the Pi)
│   ├── train_baseline.py        trains + tests the logistic regression
│   ├── models/                  exported model (.json) and test report used on the Pi
│   ├── mlp_test/                neural network (MLP) vs logistic regression comparison
│   │                            (train_mlp.py, liveness_mlp.py, its model and report)
│   └── notebooks/               scratch notebooks
│
├── hardware/amplifier/          LTspice simulations of the Class-AB amplifier
├── docs/analysis_board.md       Pi setup, wiring, packet format, service, troubleshooting
│
└── Board2.kicad_pcb/ + Board2.kicad_pcb-*.gbr / *.pdf / gerbers/
                                 Board 2 KiCad project and fabrication outputs
```

## Where to start

- **Running or fixing the Pi:** [docs/analysis_board.md](docs/analysis_board.md)
- **Flashing Board 1:** open `firmware/board1_pulseprint/board1_pulseprint.ino` in the
  Arduino IDE, board "ESP32S3 Dev Module"
- **Retraining the model:** from `Data_Training/`, run `venv/bin/python train_baseline.py`,
  then copy `models/liveness_baseline.json` to the Pi
