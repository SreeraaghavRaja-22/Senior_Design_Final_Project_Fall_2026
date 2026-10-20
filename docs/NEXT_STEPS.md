# Next Steps: PPG Liveness Model

Plan for the fingerprint sensor's liveness check (is a real finger on the sensor?), as of 2026-10-20.

## Architecture

```
PPG sensor ──> ESP32 ──UART──> Pi Zero 2 W ──> preprocess.py + model ──> live / spoof
                (sample at fixed rate)   (rolling window, inference, logging)
```

- **ESP32:** samples the PPG sensor at a fixed rate and streams readings over UART. Optionally drives the OLED.
- **Pi Zero 2 W (`tenz`):** reads the stream, logs it during data collection, runs the model in deployment.
- **MacBook:** all training. HiPerGator is not needed; the model is small and trains in minutes on a laptop CPU.
- **Tailscale:** already set up. Reach the Pi from anywhere with `ssh tenz@tenz` (Tailscale IP `100.98.240.118`).

## Why UART instead of Wi-Fi

The model depends on evenly spaced samples. UART delivers them in order, with steady timing and no drops. Wi-Fi adds jitter and packet loss. Use Wi-Fi only if the sensor must be physically separate from the Pi. In that case, send batched samples with sequence numbers and ESP32 timestamps over UDP or MQTT.

## Tasks

### 1. Wire the ESP32 to the Pi over UART

- [ ] ESP32 TX → Pi RX (GPIO15, physical pin 10)
- [ ] ESP32 RX → Pi TX (GPIO14, physical pin 8)
- [ ] GND → GND (both boards are 3.3 V logic, so no level shifter is needed)
- [ ] On the Pi: `sudo raspi-config` → Interface Options → Serial Port → login shell **No**, hardware **Yes**, then reboot
- [ ] Confirm `/dev/serial0` exists

### 2. ESP32 firmware: stream samples

- [ ] Read the PPG sensor at a fixed rate (e.g. 100 Hz) using a timer, not `vTaskDelay` drift
- [ ] Send one line per sample: `seq,timestamp_us,value\n` at 115200 baud or higher
- [ ] Keep the OLED graph if it is useful for debugging

### 3. Pi: serial logger (data collection tool)

- [ ] Python script using `pyserial` that reads `/dev/serial0` and writes CSVs to `data/raw/`
- [ ] Filename or header records: subject ID, session ID, label (`live` / `spoof`), spoof type
- [ ] Warn on gaps in `seq` (dropped samples)

### 4. Collect data

- **Live:** as many different people as possible, different fingers, light and firm pressure, cold and warm hands.
- **Spoof:** silicone, gelatin and printed fakes, empty sensor, random objects pressed on it.
- Aim for several 30–60 s recordings per person and per spoof type.

### 5. Shared preprocessing (`Data_Training/preprocess.py`)

- [ ] Bandpass filter about 0.5–5 Hz (heart-rate band)
- [ ] Cut fixed windows (2–4 s) with overlap
- [ ] Normalize each window
- The Pi imports this same file for inference, so training and deployment preprocessing stay identical.

### 6. Train (on the MacBook)

- [ ] **Split by person/session, not by window.** Windows from one recording must never be in both train and test, or accuracy will look ~99% and mean nothing.
- [ ] Baseline: hand-crafted features (pulse periodicity, signal strength vs. noise, peak regularity) + logistic regression or a small tree model. This may be good enough on its own.
- [ ] Then try a tiny Conv1D network (2–3 conv layers, global pooling, one dense layer) and keep it only if it beats the baseline.
- [ ] Report false accept rate (spoof accepted) and false reject rate (real finger rejected), not just accuracy.

### 7. Deploy to the Pi

- [ ] Do not install full TensorFlow on the Pi (too heavy for 512 MB RAM)
- [ ] Keras model → `.tflite` + `ai-edge-litert`, or → ONNX + `onnxruntime`. Scikit-learn model → `joblib` + scikit-learn
- [ ] Check that `uname -m` shows `aarch64` and a prebuilt wheel exists for the Pi's Python (3.13 on Debian trixie)
- [ ] Inference loop: rolling window → `preprocess.py` → model → live/spoof result
- [ ] Verify the Pi gives the same predictions as the Mac on a few saved windows

## Gotchas

- `Data_Training/venv` uses Python 3.14. If `import tensorflow` fails, recreate the venv with Python 3.12.
- Running `ssh ... 'bash -s' < script.sh` breaks any `sudo` prompt. Copy the script over with `scp` first, then `ssh -t`.
