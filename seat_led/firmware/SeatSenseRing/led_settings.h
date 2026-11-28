#pragma once

#include <Adafruit_NeoPixel.h>

// Number of LED pixels on one physical ring.
constexpr uint16_t LEDS_PER_RING = 12;
// First upload: true. After the one-ring test: false to enable BLE.
constexpr bool LED_TEST_ONLY = false;
// Temporary bench mode: keep ring 1 on after a power cycle.
constexpr bool LED_POWER_TEST_HOLD = false;

constexpr char DEVICE_NAME[] = "SeatSense-A";
constexpr uint8_t LED_DATA_PIN = 18;
constexpr uint8_t RING_COUNT = 12;
// Defaults for 800 kHz WS2812-compatible RGB. Confirm your LED model/order.
constexpr neoPixelType PIXEL_TYPE = NEO_GRB + NEO_KHZ800;
constexpr uint8_t TEST_BRIGHTNESS = 8;  // out of 255
constexpr uint8_t DEMO_BRIGHTNESS = 16;
constexpr uint8_t ON_RED = 255;
constexpr uint8_t ON_GREEN = 0;
constexpr uint8_t ON_BLUE = 0;
