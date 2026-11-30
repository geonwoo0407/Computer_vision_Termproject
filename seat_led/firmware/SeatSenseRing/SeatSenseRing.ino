#include <BLEDevice.h>
#include <BLEServer.h>
#include <atomic>

#include "led_settings.h"

constexpr char SERVICE_UUID[] = "ac1b0d10-1412-4b80-a91f-9c044b6b3d10";
constexpr char COMMAND_UUID[] = "ac1b0d11-1412-4b80-a91f-9c044b6b3d10";
constexpr char STATUS_UUID[] = "ac1b0d12-1412-4b80-a91f-9c044b6b3d10";
static_assert(uint32_t(RING_COUNT) * LEDS_PER_RING <= UINT16_MAX, "Pixel count too large");

static_assert(!(LED_TEST_ONLY && LED_POWER_TEST_HOLD), "Choose just one LED test mode");
constexpr unsigned long HOLD_REFRESH_MS = 1000;

Adafruit_NeoPixel pixels(RING_COUNT * LEDS_PER_RING, LED_DATA_PIN, PIXEL_TYPE);
bool powerTestActive = false;
std::atomic<bool> advertisingRestartPending{false};

void setRing(uint8_t ring, bool on) {
  const uint16_t start = uint16_t(ring - 1) * LEDS_PER_RING;
  const uint32_t color = on ? pixels.Color(ON_RED, ON_GREEN, ON_BLUE) : 0;
  pixels.fill(color, start, LEDS_PER_RING);
  pixels.show();
}

class RingCommands : public BLECharacteristicCallbacks {
 public:
  explicit RingCommands(BLECharacteristic *status) : status_(status) {}

  void onWrite(BLECharacteristic *command) override {
    // Command bytes: [request_id, ring, state]. Status prefixes those bytes.
    uint8_t reply[] = {1, 0, 0, 0};
    const size_t length = command->getLength();
    const uint8_t *data = command->getData();
    if (length != 0) {
      reply[1] = data[0];
    }
    if (length == 3) {
      reply[2] = data[1];
      reply[3] = data[2];
      if (data[1] >= 1 && data[1] <= RING_COUNT && data[2] <= 1) {
        setRing(data[1], data[2] == 1);
        reply[0] = 0;
      }
    }
    status_->setValue(reply, sizeof(reply));
    if (reply[0] == 0) {
      Serial.printf("Ring %u %s\n", unsigned(reply[2]), reply[3] == 1 ? "ON" : "OFF");
    } else {
      Serial.println("Invalid ring command; LED buffer unchanged.");
    }
  }

 private:
  BLECharacteristic *status_;
};

class RingServerCallbacks : public BLEServerCallbacks {
 public:
  void onDisconnect(BLEServer *) override {
    // Restart from loop so the BLE task can process advertising events.
    advertisingRestartPending.store(true, std::memory_order_relaxed);
  }
};

void startBle() {
  if (!BLEDevice::init(DEVICE_NAME)) {
    Serial.println("BLE initialization failed.");
    return;
  }
  BLEServer *server = BLEDevice::createServer();
  static RingServerCallbacks serverCallbacks;
  server->setCallbacks(&serverCallbacks);
  BLEService *service = server->createService(SERVICE_UUID);
  BLECharacteristic *command =
      service->createCharacteristic(COMMAND_UUID, BLECharacteristic::PROPERTY_WRITE);
  BLECharacteristic *status =
      service->createCharacteristic(STATUS_UUID, BLECharacteristic::PROPERTY_READ);
  const uint8_t initialStatus[] = {2, 0, 0, 0};
  status->setValue(initialStatus, sizeof(initialStatus));
  static RingCommands commands(status);
  command->setCallbacks(&commands);
  service->start();
  BLEAdvertising *advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  BLEDevice::startAdvertising();
  Serial.printf("%s advertising; all rings start OFF.\n", DEVICE_NAME);
}

void setup() {
  Serial.begin(115200);
  if (LEDS_PER_RING == 0 || pixels.numPixels() != RING_COUNT * LEDS_PER_RING) {
    Serial.println("Set LEDS_PER_RING to the physical pixel count in led_settings.h.");
    return;
  }
  pixels.begin();
  pixels.setBrightness(LED_TEST_ONLY ? TEST_BRIGHTNESS : DEMO_BRIGHTNESS);
  pixels.clear();
  if (LED_POWER_TEST_HOLD) {
    setRing(1, true);
    powerTestActive = true;
    Serial.println("Power test: ring 1 ON continuously.");
    return;
  }
  pixels.show();
  if (LED_TEST_ONLY) {
    delay(500);
    setRing(1, true);
    delay(800);
    setRing(1, false);
  } else {
    startBle();
  }
}

void loop() {
  delay(HOLD_REFRESH_MS);
  if (powerTestActive) {
    pixels.show();
  } else if (advertisingRestartPending.exchange(false, std::memory_order_relaxed)) {
    if (BLEDevice::getAdvertising()->start()) {
      Serial.println("SeatSense BLE advertising restarted.");
    } else {
      Serial.println("BLE advertising restart failed; retrying.");
      advertisingRestartPending.store(true, std::memory_order_relaxed);
    }
  }
}
