// PulsePrint - ESP32-S3 side of the UART link test (ESP-IDF).
//
// Sends a fake PPG signal to the Pi, one line per sample at 50 samples/s:
//     <ir_value>,<finger>\n      e.g. "50231,1"
// The finger flag turns on and off every 10 s so you can see both states.
// Anything the Pi sends back ("hello from Pi") is printed to the Serial Monitor.
//
// Wiring: GPIO 17 (TX) -> Pi pin 10 (RX), GPIO 18 (RX) <- Pi pin 8 (TX), GND <-> Pi pin 14.
// Use: copy into main/main.c of an ESP-IDF project and add esp_driver_uart to
// REQUIRES in main/CMakeLists.txt. Later, replace fake_ppg() with the real
// MAX30102 IR reading.
#include <math.h>
#include <stdio.h>
#include "driver/uart.h"
#include "esp_random.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define PI_UART   UART_NUM_1
#define PI_TX     GPIO_NUM_17
#define PI_RX     GPIO_NUM_18
#define SAMPLE_HZ 50
#define BPM       72.0f

// Looks like a raw MAX30102 IR reading: a high baseline that dips on each beat,
// with a smaller second dip (dicrotic notch), slow breathing drift and noise.
static int fake_ppg(float t, int finger)
{
    if (!finger) {
        return 300 + (int)(esp_random() % 40);   // no finger: low, noisy
    }
    float ph = fmodf(t * BPM / 60.0f, 1.0f);
    float a = (ph - 0.15f) / 0.06f;
    float b = (ph - 0.42f) / 0.08f;
    float pulse = expf(-a * a) + 0.35f * expf(-b * b);
    float drift = 150.0f * sinf(2.0f * (float)M_PI * 0.2f * t);
    return 50000 - (int)(600.0f * pulse) + (int)drift + (int)(esp_random() % 20);
}

void app_main(void)
{
    uart_config_t cfg = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(PI_UART, 1024, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(PI_UART, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(PI_UART, PI_TX, PI_RX, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    uint8_t rx[128];
    char line[24];
    uint32_t n = 0;
    TickType_t wake = xTaskGetTickCount();

    while (1) {
        int finger = (n / (SAMPLE_HZ * 10)) % 2 == 0;   // 10 s on, 10 s off
        int value = fake_ppg((float)n / SAMPLE_HZ, finger);
        int len = snprintf(line, sizeof(line), "%d,%d\n", value, finger);
        uart_write_bytes(PI_UART, line, len);
        n++;

        int got = uart_read_bytes(PI_UART, rx, sizeof(rx) - 1, 0);
        if (got > 0) {
            rx[got] = '\0';
            printf("From Pi: %s", (char *)rx);
        }

        vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000 / SAMPLE_HZ));
    }
}
