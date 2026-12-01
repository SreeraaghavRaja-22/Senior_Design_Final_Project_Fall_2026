/*
 * ===========================================================================
 *  PulsePrint — Board 1 (Data Acquisition) firmware
 *  MCU: ESP32-S3 (Arduino core for ESP32, v2.x or v3.x)
 * ===========================================================================
 *
 *  What this board does
 *  --------------------
 *   - Fingerprint: DFRobot SEN0348 (ID809 protocol, UART). Enroll + 1:N match.
 *   - PPG: samples the analog output of the IR PPG front end (TIA + bandpass)
 *     on an ADC1 pin at 200 Hz, with oversampling. Runs in its own FreeRTOS
 *     task on core 0, so fingerprint matching (blocking UART calls on core 1)
 *     never disturbs the PPG sample timing.
 *   - Streams PPG to Board 2 (Pi Zero 2 W) over UART ALL THE TIME, in the same
 *     binary format, rate and units (raw ADC counts) as the Nov 5 2026 training
 *     recordings, so the trained liveness model can be used unchanged.
 *     Board 2 runs the ML and sends back a LIVE/SPOOF verdict for the OLED.
 *   - OLED (GME12864-11, SSD1306 128x64, I2C; needs SDA/SCL pull-ups):
 *       * normal use  -> live PPG waveform (idle and during a scan)
 *       * enrolling   -> the captured fingerprint image after each touch
 *   - Push button: HOLD to enroll a new fingerprint (see BUTTON below).
 *
 *  BUTTON (active-low, wired button -> GND, internal pull-up)
 *  ----------------------------------------------------------
 *   short press  (< 1.5 s) : show how many fingerprints are stored
 *   hold         (>= 1.5 s): release -> ENROLL a new fingerprint (3 touches)
 *   long hold    (>= 6 s)  : release -> DELETE ALL stored fingerprints
 *  The OLED tells you which action will happen when you let go.
 *
 *  UART protocol, Board 1 -> Board 2   (binary frames, 115200 8N1)
 *  ---------------------------------------------------------------
 *   Every frame:  AA 55 | type | seq | len | payload (len bytes) | CRC16 (LE)
 *     CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, seq, len, payload.
 *     Matches pi_ppg_receiver.py (binascii.crc_hqx(body, 0xFFFF)).
 *
 *   type 0x01  PPG, sent every 50 ms (10 samples), always, even when idle
 *     payload: uint32 index of the first sample (counts up from boot, LE)
 *              uint8  session flag: 1 while a verify session is running
 *                     (Board 2 starts its liveness check when this turns on)
 *              10 x uint16 raw ADC counts 0-4095 (LE), 200 Hz
 *
 *   type 0x02  EVENT, ASCII text payload (no newline):
 *     BOOT                     board started
 *     SESSION,<sid>            new verify attempt started (fingers placed)
 *     FP,<sid>,<id>            fingerprint result: id>0 = matched stored ID,
 *                              0 = no match, -1 = capture failed
 *     END,<sid>,<count>        PPG window for the OLED progress bar finished
 *     ENROLL,<id>              new fingerprint stored under <id>
 *     CLEARED                  all fingerprints deleted
 *
 *  UART protocol, Board 2 -> Board 1   (ASCII lines; Board 1 waits ML_REPLY_TIMEOUT_MS)
 *  -----------------------------------------------------------------------------------
 *   RESULT,LIVE                or   RESULT,LIVE,0.93
 *   RESULT,SPOOF               or   RESULT,SPOOF,0.12
 *   RESULT,RETRY               Board 2 lost PPG samples; shows "RETRY / Signal lost"
 *
 *  Libraries (Arduino Library Manager)
 *  -----------------------------------
 *   - DFRobot_ID809        (SEN0348 driver)
 *   - Adafruit SSD1306     (+ Adafruit GFX Library + Adafruit BusIO)
 *
 *  Arduino IDE board settings: "ESP32S3 Dev Module", USB CDC On Boot: Enabled
 *  (only matters for the USB debug output).
 * ===========================================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>         // controller is an SSD1306 (per datasheet)
#include <DFRobot_ID809.h>

// The LED mode/color enums live INSIDE the DFRobot_ID809 class, so they need
// the class prefix. These aliases let the rest of the code use the short names.
constexpr auto eBreathing   = DFRobot_ID809::eBreathing;
constexpr auto eFastBlink   = DFRobot_ID809::eFastBlink;
constexpr auto eKeepsOn     = DFRobot_ID809::eKeepsOn;
constexpr auto eNormalClose = DFRobot_ID809::eNormalClose;
constexpr auto eLEDGreen    = DFRobot_ID809::eLEDGreen;
constexpr auto eLEDRed      = DFRobot_ID809::eLEDRed;
constexpr auto eLEDYellow   = DFRobot_ID809::eLEDYellow;
constexpr auto eLEDBlue     = DFRobot_ID809::eLEDBlue;
constexpr auto eLEDMagenta  = DFRobot_ID809::eLEDMagenta;

// ===========================================================================
//  PIN MAP  —  CHANGE THESE TO MATCH YOUR SCHEMATIC
// ===========================================================================
#define PIN_PPG        4   // PPG analog out. MUST be an ADC1 pin (GPIO1–GPIO10)
#define PIN_FP_RX     18   // ESP32 RX  <-  SEN0348 TX
#define PIN_FP_TX     17   // ESP32 TX  ->  SEN0348 RX
#define PIN_FP_IRQ     8   // SEN0348 IRQ (goes HIGH when a finger touches)
#define PIN_PI_TX     47   // ESP32 TX  ->  Pi RXD (GPIO15, header pin 10)
#define PIN_PI_RX     21   // ESP32 RX  <-  Pi TXD (GPIO14, header pin 8)
#define PIN_OLED_SDA  39
#define PIN_OLED_SCL  40
#define PIN_BUTTON     1   // push button to GND (internal pull-up used)

// ===========================================================================
//  SETTINGS
// ===========================================================================
#define PPG_FS_HZ            200    // PPG sample rate (Hz). Must match the model (200)
#define PPG_OVERSAMPLE        16    // ADC reads averaged per sample (noise reduction)
#define PPG_WINDOW_S           9    // seconds per verify attempt (OLED progress bar). Board 2
                                    // waits 1-4 s for the finger-placement swing to settle,
                                    // then records 6 s, so its reply comes ~7.5-10.5 s in;
                                    // this + ML_REPLY_TIMEOUT_MS must stay above that
#define PPG_FRAME_SAMPLES     10    // samples per binary frame -> 20 frames/s

#define FP_BAUD           115200    // SEN0348 default
#define PI_BAUD           115200

#define FINGER_SETTLE_MS     150    // wait after touch before capturing
#define VERIFY_CAPTURE_TO      5    // library timeout units for verify capture
#define ENROLL_WAIT_MS     10000    // how long to wait for each enroll touch
#define ENROLL_SAMPLES         3    // SEN0348 needs 3 captures per enrollment
#define ENROLL_MAX_FAILS       3

#define HOLD_ENROLL_MS      1500
#define HOLD_DELETE_MS      6000
#define ENABLE_DELETE_ALL      1    // set 0 to disable the 6 s "delete all" hold

#define SHOW_FP_IMAGE          1    // draw the fingerprint on the OLED (~0.6 s extra)
#define ML_REPLY_TIMEOUT_MS 3000    // how long to wait for Board 2's verdict
#define RESULT_SHOW_MS      3000

// OLED waveform scale (fixed, no autoscaling). Full ADC range by default.
// Narrow it (e.g. 1400 / 1900) to zoom in on the pulse around V_ref.
#define PPG_PLOT_MIN_MV        0
#define PPG_PLOT_MAX_MV     3300

#define USB_DEBUG              1    // mirror PPG (mV) to USB serial (Arduino Serial Plotter)

// Binary link to Board 2
#define FRAME_SYNC0         0xAA
#define FRAME_SYNC1         0x55
#define FRAME_TYPE_PPG      0x01
#define FRAME_TYPE_EVENT    0x02
#define FRAME_MAX_PAYLOAD     64

// ===========================================================================
//  OBJECTS / GLOBALS
// ===========================================================================
HardwareSerial FPSerial(1);   // UART1 -> fingerprint sensor
HardwareSerial PiSerial(2);   // UART2 -> Raspberry Pi (Board 2)

DFRobot_ID809 fingerprint;
Adafruit_SSD1306 oled(128, 64, &Wire, -1, 100000, 100000);  // 100 kHz I2C

volatile bool fingerTouched = false;          // set by the IRQ interrupt
void IRAM_ATTR onFingerTouch() { fingerTouched = true; }

// ---- PPG shared state (written by PPG task on core 0, read by loop on core 1)
volatile bool     ppgRunning = false;
volatile uint32_t ppgCount   = 0;
const    uint32_t ppgTarget  = (uint32_t)PPG_FS_HZ * PPG_WINDOW_S;
volatile uint32_t sessionId  = 0;
volatile bool     sessionActive = false;      // sent to Board 2 in every PPG frame

#define WAVE_LEN   128                      // decimated buffer for the OLED plot
#define WAVE_DECIM 8                        // keep every 8th sample -> 128 px = 5.1 s at 200 Hz
volatile uint16_t wave[WAVE_LEN];
volatile uint16_t waveHead  = 0;
volatile uint16_t waveFill  = 0;
volatile uint16_t ppgLatestMv = 0;

// Idle screen = live PPG. Any other screen (text, enroll, etc.) turns this off
// until showIdle() is called again.
bool     idleScreenActive = false;
uint8_t  storedCount      = 0;              // cached so idle redraws don't poll the sensor
#define  IDLE_FRAME_MS   150                // ~7 fps (a full frame takes ~95 ms at 100 kHz)

#if SHOW_FP_IMAGE
static uint8_t fpRaw[80 * 80];              // quarter image from the sensor (6400 B)
static uint8_t fpBmp[64 * 64 / 8];          // 1-bit 64x64 version for the OLED
static bool    fpBmpValid = false;
#endif

// ===========================================================================
//  UART TO BOARD 2
// ===========================================================================
// Frames are built whole, then sent in ONE write under a lock, so frames from
// the PPG task (core 0) and the main loop (core 1) never get interleaved.
SemaphoreHandle_t piTxLock;

uint16_t crc16Ccitt(const uint8_t *data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; b++)
      crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
  }
  return crc;
}

void sendFrame(uint8_t type, const uint8_t *payload, uint8_t len) {
  static uint8_t seq = 0;
  if (len > FRAME_MAX_PAYLOAD) len = FRAME_MAX_PAYLOAD;
  uint8_t frame[5 + FRAME_MAX_PAYLOAD + 2];
  xSemaphoreTake(piTxLock, portMAX_DELAY);
  frame[0] = FRAME_SYNC0;
  frame[1] = FRAME_SYNC1;
  frame[2] = type;
  frame[3] = seq++;
  frame[4] = len;
  memcpy(&frame[5], payload, len);
  uint16_t crc = crc16Ccitt(&frame[2], 3 + len);   // type, seq, len, payload
  frame[5 + len] = crc & 0xFF;
  frame[6 + len] = crc >> 8;
  PiSerial.write(frame, 7 + len);
  xSemaphoreGive(piTxLock);
}

// Event message (BOOT, SESSION, FP, ...) as an ASCII payload in a type 0x02 frame
void piSend(const char *fmt, ...) {
  char text[FRAME_MAX_PAYLOAD + 1];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(text, sizeof(text), fmt, args);
  va_end(args);
  if (n > 0) sendFrame(FRAME_TYPE_EVENT, (const uint8_t *)text, min(n, FRAME_MAX_PAYLOAD));
}

// Read one line from Board 2 (non-blocking accumulate, returns true when complete)
bool piReadLine(char *out, size_t maxLen) {
  static char   buf[48];
  static size_t len = 0;
  while (PiSerial.available()) {
    char c = PiSerial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      buf[len] = '\0';
      strncpy(out, buf, maxLen);
      len = 0;
      return true;
    }
    if (len < sizeof(buf) - 1) buf[len++] = c;
  }
  return false;
}

// ===========================================================================
//  PPG SAMPLING TASK  (core 0, fixed rate)
// ===========================================================================
void ppgTask(void *) {
  const TickType_t period = pdMS_TO_TICKS(1000 / PPG_FS_HZ);
  TickType_t lastWake = xTaskGetTickCount();

  uint32_t sampleIndex = 0;                 // counts up from boot; Board 2 spots lost frames
  uint8_t  payload[5 + 2 * PPG_FRAME_SAMPLES];
  uint8_t  inFrame = 0;

  for (;;) {
    vTaskDelayUntil(&lastWake, period);     // exact cadence, no drift

    // Raw counts go to Board 2 (same units as the training data); millivolts
    // drive the OLED exactly as before. Both oversampled + averaged.
    uint32_t accRaw = 0, accMv = 0;
    for (int k = 0; k < PPG_OVERSAMPLE; k++) {
      accRaw += analogRead(PIN_PPG);
      accMv  += analogReadMilliVolts(PIN_PPG);
    }
    uint16_t raw = accRaw / PPG_OVERSAMPLE;
    uint16_t mv  = accMv / PPG_OVERSAMPLE;
    ppgLatestMv = mv;
#if USB_DEBUG
    Serial.println(mv);                     // open Tools > Serial Plotter
#endif

    static uint32_t tick = 0;
    if (tick++ % WAVE_DECIM == 0) {         // feed the OLED waveform buffer
      wave[waveHead] = mv;
      waveHead = (waveHead + 1) % WAVE_LEN;
      if (waveFill < WAVE_LEN) waveFill++;
    }

    // Stream every sample to Board 2, PPG_FRAME_SAMPLES per frame
    if (inFrame == 0) {
      memcpy(&payload[0], &sampleIndex, 4); // ESP32 is little-endian, as the Pi expects
    }
    payload[5 + 2 * inFrame]     = raw & 0xFF;
    payload[5 + 2 * inFrame + 1] = raw >> 8;
    sampleIndex++;
    if (++inFrame == PPG_FRAME_SAMPLES) {
      payload[4] = sessionActive ? 1 : 0;
      sendFrame(FRAME_TYPE_PPG, payload, sizeof(payload));
      inFrame = 0;
    }

    // Verify-window bookkeeping for the OLED progress bar
    if (!ppgRunning) continue;
    ppgCount = ppgCount + 1;
    if (ppgCount >= ppgTarget) {
      ppgRunning = false;
      piSend("END,%lu,%lu", (unsigned long)sessionId, (unsigned long)ppgCount);
    }
  }
}

void startPpgWindow() {
  ppgCount = 0;
  ppgRunning = true;
}

// ===========================================================================
//  OLED HELPERS
// ===========================================================================
void showText(const char *l1, const char *l2 = "", const char *l3 = "",
              const char *l4 = "", uint8_t bigFirstLine = 1) {
  idleScreenActive = false;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(bigFirstLine ? 2 : 1);
  oled.setCursor(0, 0);
  oled.println(l1);
  oled.setTextSize(1);
  oled.setCursor(0, bigFirstLine ? 22 : 12);
  oled.println(l2);
  oled.setCursor(0, bigFirstLine ? 34 : 24);
  oled.println(l3);
  oled.setCursor(0, bigFirstLine ? 46 : 36);
  oled.println(l4);
  oled.display();
}

// Draw the last plotW decimated PPG samples on a FIXED mV scale, rows top..bot
void drawWave(int plotX, int plotW, int top, int bot) {
  uint16_t n = waveFill;
  if (n > plotW) n = plotW;
  if (n < 3) return;
  uint16_t snap[128];
  uint16_t head = waveHead;
  for (uint16_t i = 0; i < n; i++)
    snap[i] = wave[(head + WAVE_LEN - n + i) % WAVE_LEN];
  // Fixed vertical scale: PPG_PLOT_MIN_MV at the bottom, PPG_PLOT_MAX_MV at the top
  const int32_t lo = PPG_PLOT_MIN_MV, hi = PPG_PLOT_MAX_MV;
  auto toY = [&](uint16_t mv) {
    int32_t v = constrain((int32_t)mv, lo, hi);          // clip out-of-range samples
    return (int)(bot - (v - lo) * (bot - top) / (hi - lo));
  };
  for (uint16_t i = 1; i < n; i++)
    oled.drawLine(plotX + i - 1, toY(snap[i - 1]), plotX + i, toY(snap[i]), SSD1306_WHITE);
}

// One frame of the idle screen: live PPG + status line
void drawIdleFrame() {
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  oled.printf("PPG %4u mV", (unsigned)ppgLatestMv);
  oled.setCursor(80, 0);
  oled.printf("Saved:%u", storedCount);
  drawWave(0, 128, 11, 53);
  oled.setCursor(0, 56);
  oled.print("Hold btn = enroll");
  oled.display();
}

// Switch to the idle (live PPG) screen; loop() keeps it refreshing
void showIdle() {
  uint8_t c = fingerprint.getEnrollCount();
  storedCount = (c == ERR_ID809) ? 0 : c;
  idleScreenActive = true;
  drawIdleFrame();
}

#if SHOW_FP_IMAGE
// Grab the 80x80 quarter image, downscale to 64x64, threshold to 1-bit.
void captureFingerprintImage() {
  fpBmpValid = false;
  if (fingerprint.getQuarterFingerImage(fpRaw) == ERR_ID809) return;

  uint32_t sum = 0;
  for (int i = 0; i < 80 * 80; i++) sum += fpRaw[i];
  uint8_t thr = sum / (80 * 80);           // threshold at the mean brightness

  memset(fpBmp, 0, sizeof(fpBmp));
  for (int y = 0; y < 64; y++) {
    for (int x = 0; x < 64; x++) {
      uint8_t px = fpRaw[(y * 80 / 64) * 80 + (x * 80 / 64)];
      if (px < thr) fpBmp[(y * 64 + x) / 8] |= (0x80 >> (x % 8));  // ridge -> lit
    }
  }
  fpBmpValid = true;
}
#endif

// Live screen during the PPG window: FP result + waveform + progress bar
void drawPpgScreen(int fpResult) {
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  if (fpResult > 0)       oled.printf("FP: ID %d", fpResult);
  else if (fpResult == 0) oled.print("FP: no match");
  else                    oled.print("FP: ...");
  oled.setCursor(74, 0);
  oled.printf("%4u mV", (unsigned)ppgLatestMv);

  drawWave(0, 128, 11, 54);

  uint32_t done = ppgCount;
  oled.drawRect(0, 58, 128, 6, SSD1306_WHITE);
  oled.fillRect(0, 58, (int32_t)128 * done / ppgTarget, 6, SSD1306_WHITE);
  oled.display();
}

#if SHOW_FP_IMAGE
// Enroll screen: captured fingerprint on the left, status text on the right
void drawEnrollImage(const char *title, const char *l1, const char *l2) {
  idleScreenActive = false;
  oled.clearDisplay();
  if (fpBmpValid) oled.drawBitmap(0, 0, fpBmp, 64, 64, SSD1306_WHITE);
  else { oled.setCursor(4, 28); oled.setTextSize(1); oled.print("(no image)"); }
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(68, 4);  oled.print(title);
  oled.setCursor(68, 24); oled.print(l1);
  oled.setCursor(68, 36); oled.print(l2);
  oled.display();
}
#endif

// ===========================================================================
//  FINGERPRINT HELPERS
// ===========================================================================
// The library keeps a private "capture counter" that only resets after a
// successful store or search. If an enrollment is aborted halfway, that
// counter is left stale and breaks the NEXT enrollment. Re-creating the
// object resets it (all its members are plain values, so this is safe).
void resetFingerprintLib() {
  fingerprint = DFRobot_ID809();
  fingerprint.begin(FPSerial);
}

void waitForFingerLift() {
  while (fingerprint.detectFinger()) delay(50);
  delay(200);
  fingerTouched = false;
}

// ===========================================================================
//  VERIFY SESSION  (fingers placed -> FP match + PPG window -> verdict)
// ===========================================================================
void runVerifySession() {
  sessionId = sessionId + 1;
  while (PiSerial.available()) PiSerial.read();      // drop stale replies
  piSend("SESSION,%lu", (unsigned long)sessionId);
  sessionActive = true;                              // Board 2 starts its check now

  // 1) Start PPG right away; it runs on core 0 while we match the print here.
  startPpgWindow();
  fingerprint.ctrlLED(eBreathing, eLEDBlue, 0);
  showText("Scanning", "Keep both fingers", "still on the sensors");

  // 2) Fingerprint capture + 1:N search (RAM buffer 0 explicitly)
  int fpResult = -1;
  if (fingerprint.collectionFingerprint(VERIFY_CAPTURE_TO, 0) != ERR_ID809) {
    uint8_t id = fingerprint.search();               // ID, or 0 = no match
    fpResult = (id == ERR_ID809) ? -1 : id;
  }
  piSend("FP,%lu,%d", (unsigned long)sessionId, fpResult);
  fingerprint.ctrlLED(eKeepsOn, fpResult > 0 ? eLEDGreen : eLEDRed, 0);

  // 3) Show the live waveform until the PPG window completes
  while (ppgRunning) {
    drawPpgScreen(fpResult);
    delay(50);                                       // ~20 fps
  }

  // 4) Wait for Board 2's ML verdict
  showText("Analyzing", "Waiting for Board 2...");
  char line[48];
  int  live = -1;                                    // -1 none, 0 spoof, 1 live, 2 retry
  char prob[12] = "";
  uint32_t t0 = millis();
  while (millis() - t0 < ML_REPLY_TIMEOUT_MS) {
    if (piReadLine(line, sizeof(line))) {
      if (strncmp(line, "RESULT,LIVE", 11) == 0)  live = 1;
      if (strncmp(line, "RESULT,SPOOF", 12) == 0) live = 0;
      if (strncmp(line, "RESULT,RETRY", 12) == 0) live = 2;   // Board 2 lost PPG samples
      if (live >= 0) {
        char *comma = strchr(line + 7, ',');         // optional probability field
        if (comma) strncpy(prob, comma + 1, sizeof(prob) - 1);
        break;
      }
    }
    delay(5);
  }

  // 5) Final result
  char l2[24], l3[24];
  snprintf(l2, sizeof(l2), fpResult > 0 ? "Fingerprint ID %d" : "Unknown fingerprint", fpResult);
  if (live == 1)      snprintf(l3, sizeof(l3), "Liveness: LIVE %s", prob);
  else if (live == 0) snprintf(l3, sizeof(l3), "Liveness: SPOOF %s", prob);
  else if (live == 2) snprintf(l3, sizeof(l3), "Liveness: signal lost");
  else                snprintf(l3, sizeof(l3), "Liveness: no reply");

  if (fpResult > 0 && live == 1) {
    showText("GRANTED", l2, l3);
    fingerprint.ctrlLED(eKeepsOn, eLEDGreen, 0);
  } else if (live == 0) {
    showText("SPOOF!", l2, l3);
    fingerprint.ctrlLED(eFastBlink, eLEDMagenta, 5);
  } else if (live == 2) {
    showText("RETRY", "Signal lost", l2, "Try again");
    fingerprint.ctrlLED(eFastBlink, eLEDYellow, 3);
  } else if (fpResult <= 0) {
    showText("DENIED", l2, l3);
    fingerprint.ctrlLED(eFastBlink, eLEDRed, 3);
  } else {
    showText("FP OK", l2, l3, "(ML board silent)");
    fingerprint.ctrlLED(eKeepsOn, eLEDYellow, 0);
  }

  delay(RESULT_SHOW_MS);
  showText("Done", "Lift your fingers");
  waitForFingerLift();
  sessionActive = false;                             // next touch = new check on Board 2
  fingerprint.ctrlLED(eNormalClose, eLEDBlue, 0);
  showIdle();
}

// ===========================================================================
//  ENROLL  (button hold)
// ===========================================================================
void runEnroll() {
  resetFingerprintLib();                             // clean capture counter

  uint8_t id = fingerprint.getEmptyID();
  if (id == ERR_ID809) {
    showText("FULL", "No free fingerprint", "slots left");
    fingerprint.ctrlLED(eFastBlink, eLEDRed, 3);
    delay(2500);
    showIdle();
    return;
  }

  char title[16], step[24];
  snprintf(title, sizeof(title), "ENROLL %u", id);
  uint8_t got = 0, fails = 0;

  while (got < ENROLL_SAMPLES) {
    snprintf(step, sizeof(step), "Touch %u of %u", got + 1, ENROLL_SAMPLES);
    showText(title, "Place finger on", "the fingerprint sensor", step);
    fingerprint.ctrlLED(eBreathing, eLEDBlue, 0);

    // Wait for a touch ourselves so we control the timeout in real ms
    uint32_t t0 = millis();
    while (!fingerprint.detectFinger() && millis() - t0 < ENROLL_WAIT_MS) delay(30);
    bool ok = false;
    if (millis() - t0 < ENROLL_WAIT_MS) {
      delay(FINGER_SETTLE_MS);
      ok = (fingerprint.collectionFingerprint(1) != ERR_ID809);
    }

    if (ok) {
      got++;
      fingerprint.ctrlLED(eFastBlink, eLEDYellow, 2);
#if SHOW_FP_IMAGE
      captureFingerprintImage();                     // finger is still on the sensor
      char prog[12];
      snprintf(prog, sizeof(prog), "%u/%u OK", got, ENROLL_SAMPLES);
      drawEnrollImage(title, prog, "Lift up");
#else
      showText(title, "Got it!", "Lift your finger");
#endif
      waitForFingerLift();
    } else {
      fails++;
      fingerprint.ctrlLED(eFastBlink, eLEDRed, 2);
      showText(title, "Capture failed:", fingerprint.getErrorDescription().c_str());
      delay(1200);
      if (fails >= ENROLL_MAX_FAILS) {
        showText("CANCEL", "Enrollment aborted", "Too many failures");
        resetFingerprintLib();                       // don't leave a stale counter
        delay(2000);
        showIdle();
        return;
      }
    }
  }

  if (fingerprint.storeFingerprint(id) != ERR_ID809) {
    snprintf(step, sizeof(step), "Saved as ID %u", id);
    showText("SAVED", step);
    fingerprint.ctrlLED(eKeepsOn, eLEDGreen, 0);
    piSend("ENROLL,%u", id);
  } else {
    showText("FAILED", "Could not store:", fingerprint.getErrorDescription().c_str());
    fingerprint.ctrlLED(eFastBlink, eLEDRed, 3);
    resetFingerprintLib();
  }
  delay(2000);
  fingerprint.ctrlLED(eNormalClose, eLEDBlue, 0);
  fingerTouched = false;
  showIdle();
}

void runDeleteAll() {
  if (fingerprint.delFingerprint(DELALL) != ERR_ID809) {
    showText("CLEARED", "All fingerprints", "deleted");
    piSend("CLEARED");
  } else {
    showText("ERROR", "Delete failed");
  }
  delay(2000);
  showIdle();
}

// ===========================================================================
//  BUTTON  (non-blocking: short press / hold / long hold, acted on release)
// ===========================================================================
// Returns true while the button is held, so the loop won't start a scan then.
bool handleButton() {
  static bool     lastPressed = false;
  static uint32_t pressStart  = 0;
  static uint8_t  hint        = 0;     // 0 none, 1 enroll shown, 2 delete shown

  bool pressed = (digitalRead(PIN_BUTTON) == LOW);
  uint32_t now = millis();

  if (pressed && !lastPressed) { pressStart = now; hint = 0; }

  if (pressed) {
    uint32_t held = now - pressStart;
#if ENABLE_DELETE_ALL
    if (held >= HOLD_DELETE_MS && hint < 2) {
      showText("DELETE?", "Release now to", "DELETE ALL prints");
      hint = 2;
    } else
#endif
    if (held >= HOLD_ENROLL_MS && hint < 1) {
      showText("ENROLL", "Release to start", "enrolling a finger");
      hint = 1;
    }
  }

  if (!pressed && lastPressed) {
    uint32_t held = now - pressStart;
    if (held < 40) {
      // bounce, ignore
    }
#if ENABLE_DELETE_ALL
    else if (held >= HOLD_DELETE_MS) runDeleteAll();
#endif
    else if (held >= HOLD_ENROLL_MS) runEnroll();
    else {
      uint8_t c = fingerprint.getEnrollCount();
      char l[24];
      snprintf(l, sizeof(l), "%u fingerprint(s)", c == ERR_ID809 ? 0 : c);
      showText("STORED", l);
      delay(1500);
      showIdle();
    }
  }

  lastPressed = pressed;
  return pressed;
}

// ===========================================================================
//  SETUP / LOOP
// ===========================================================================
void setup() {
  Serial.begin(115200);                       // USB debug (optional)

  // Radios off: the ESP32-S3 ADC picks up noise from Wi-Fi/BT activity
  WiFi.mode(WIFI_OFF);
  btStop();

  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_FP_IRQ, INPUT_PULLDOWN);
  analogReadResolution(12);                   // default attenuation = 11 dB (~0–3.1 V)
  pinMode(PIN_PPG, INPUT);

  // OLED
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL, 100000);
  delay(250);                                 // let the OLED finish its power-on reset
  // SSD1306_SWITCHCAPVCC = turn on the internal charge pump (8Dh,14h), which
  // makes the ~7.5 V the panel needs. Without it the screen stays dark after
  // a cold power-up. Last arg false = don't re-run Wire.begin() on default pins.
  if (!oled.begin(SSD1306_SWITCHCAPVCC, 0x3C, true, false)) {
    Serial.println("OLED init failed");
  }
  showText("PulsePrint", "Booting...");

  // UARTs
  piTxLock = xSemaphoreCreateMutex();
  PiSerial.begin(PI_BAUD, SERIAL_8N1, PIN_PI_RX, PIN_PI_TX);
  FPSerial.begin(FP_BAUD, SERIAL_8N1, PIN_FP_RX, PIN_FP_TX);

  // PPG task on core 0 (Arduino loop runs on core 1), high priority.
  // Started before the fingerprint check so Board 2 gets data even if the
  // sensor is missing.
  xTaskCreatePinnedToCore(ppgTask, "ppg", 4096, nullptr, 5, nullptr, 0);

  // Fingerprint sensor
  fingerprint.begin(FPSerial);
  uint32_t t0 = millis();
  while (!fingerprint.isConnected()) {
    showText("FP ERROR", "SEN0348 not answering", "Check TX/RX swap,", "power, baud");
    delay(1000);
    if (millis() - t0 > 15000) break;         // keep going so you can still debug PPG
  }
  fingerprint.ctrlLED(eNormalClose, eLEDBlue, 0);

  attachInterrupt(digitalPinToInterrupt(PIN_FP_IRQ), onFingerTouch, RISING);

  piSend("BOOT");
  showIdle();
}

void loop() {
  bool buttonHeld = handleButton();

  // Interrupt flag OR level check (catches a finger already resting at boot)
  if (!buttonHeld && (fingerTouched || digitalRead(PIN_FP_IRQ) == HIGH)) {
    delay(FINGER_SETTLE_MS);
    if (fingerprint.detectFinger()) runVerifySession();
    else fingerTouched = false;               // brush / false trigger
  }

  // Keep the live PPG idle screen refreshing
  static uint32_t lastFrame = 0;
  if (idleScreenActive && millis() - lastFrame >= IDLE_FRAME_MS) {
    lastFrame = millis();
    drawIdleFrame();
  }

  delay(10);
}
