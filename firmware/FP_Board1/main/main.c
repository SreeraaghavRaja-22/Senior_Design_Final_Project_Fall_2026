#include <stdio.h>
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>

#define OLED_SDA GPIO_NUM_4
#define OLED_SCL GPIO_NUM_5
#define OLED_ADDR 0x3C
#define MAX_CLK 400000

i2c_master_bus_config_t oled_mst_config = {
    .clk_source = I2C_CLK_SRC_DEFAULT,
    .i2c_port = I2C_NUM_0,
    .sda_io_num = OLED_SDA,
    .scl_io_num = OLED_SCL,
    .glitch_ignore_cnt = 7, 
    .flags.enable_internal_pullup = true
};

i2c_master_bus_handle_t oled_bus_handle;

i2c_device_config_t oled_dev_config = {
    .dev_addr_length = I2C_ADDR_BIT_LEN_7, 
    .device_address = OLED_ADDR,
    .scl_speed_hz = MAX_CLK // from OLED i2c timing characteristics 1/2.5E-6
};

i2c_master_dev_handle_t oled_dev_handle;

// 1025 bytes total: 1 control byte (0x40) + 1024 bytes of pixel data
uint8_t display_buffer[1025]; 
uint8_t ppg_data[128] = {0}; // Holds your incoming Y-values (0-63)

// Maps (x,y) to the correct bit in the frame buffer
void draw_pixel(int x, int y) {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    
    // The +1 offsets the 0x40 control byte at index 0
    display_buffer[x + (y / 8) * 128 + 1] |= (1 << (y % 8)); 
}

void app_main(void)
{
    ESP_ERROR_CHECK(i2c_new_master_bus(&oled_mst_config, &oled_bus_handle));
    ESP_ERROR_CHECK(i2c_master_bus_add_device(oled_bus_handle, &oled_dev_config, &oled_dev_handle));
    uint8_t oled_init_sequence[] = {
        0x00, 
        0xAE,       // Display OFF
        0x20, 0x00, // Set Memory Addressing Mode to Horizontal
        0x21, 0, 127, // Set Column Address 0-127
        0x22, 0, 7,   // Set Page Address 0-7
        0x8D, 0x14, // Enable charge pump
        0xAF        // Display ON
    };

    ESP_ERROR_CHECK(i2c_master_probe(oled_bus_handle, OLED_ADDR, -1));
    ESP_ERROR_CHECK(i2c_master_transmit(oled_dev_handle, oled_init_sequence, sizeof(oled_init_sequence), -1));

   // Initialize the buffer control byte (0x40 means "pixel data coming")
    display_buffer[0] = 0x40; 

    while(1) {
        // 1. Shift the historical data left by 1 index
        memmove(ppg_data, ppg_data + 1, 127);
        
        // 2. Insert your new sensor reading at the end (scaled between 0 and 63)
        uint8_t new_sensor_value = 32; // Replace with actual ADC/I2C sensor read
        ppg_data[127] = new_sensor_value;

        // 3. Clear the previous frame (skip index 0)
        memset(&display_buffer[1], 0, 1024);

        // 4. Draw the new graph into the buffer
        for (int i = 0; i < 128; i++) {
            draw_pixel(i, ppg_data[i]);
            
            // Optional: Draw lines between points instead of just dots
            // if (i > 0) draw_line(i-1, ppg_data[i-1], i, ppg_data[i]); 
        }

        // 5. Blast the entire buffer to the display via DMA/I2C
        ESP_ERROR_CHECK(i2c_master_transmit(oled_dev_handle, display_buffer, sizeof(display_buffer), -1));

        // 6. Wait before next frame (e.g., 30fps = ~33ms)
        vTaskDelay(pdMS_TO_TICKS(33));
    }

}