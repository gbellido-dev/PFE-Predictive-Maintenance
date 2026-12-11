/*
 * T114_vibe_recorder.ino -- raw vibration recorder for building datasets
 * =====================================================================
 * Same board and wiring as T114_vibe_bridge (Heltec Mesh Node T114 +
 * ADXL355 on software SPI, pins 44/47/10/33). No LoRa, no AI: it only
 * streams raw accelerometer samples over USB to training/record.py.
 *
 * Timing comes from the ADXL355's own clock: the sensor runs at ODR 1000 Hz
 * and we drain its FIFO, so there are no duplicated/missed samples due to
 * loop jitter (unlike a micros() polling loop).
 *
 * Serial protocol (USB CDC, text, one line per message):
 *   PC -> board:  "START\n"  begin streaming     "STOP\n"  stop
 *                 "INFO\n"   print sensor info
 *   board -> PC:  "x,y,z"                 raw 20-bit counts (g = count / 256000)
 *                 "#B,<total>,<ovr>"      every 1000 samples: total samples sent
 *                                          and FIFO overflow counter (data lost
 *                                          inside the sensor if it increases)
 *                 "#..."                  any other line starting with '#' = info
 * =====================================================================
 */
#include "Arduino.h"

// ---------------- ADXL355 (same pins as T114_vibe_bridge) ----------------
const int PIN_CS = 44, PIN_SCK = 47, PIN_MOSI = 10, PIN_MISO = 33;
const uint8_t REG_DEVID_AD = 0x00, REG_STATUS = 0x04, REG_FIFO_ENTRIES = 0x05;
const uint8_t REG_FIFO_DATA = 0x11, REG_FILTER = 0x28, REG_RANGE = 0x2C;
const uint8_t REG_POWER_CTL = 0x2D, REG_RESET = 0x2F;
const uint8_t RANGE_2G = 0x01, ODR_1000HZ = 0x02;
const float   LSB_PER_G = 256000.0f;
const uint32_t BLOCK = 1000;            // marker every 1000 samples (= 1 s)

bool haveSensor = false, streaming = false;
uint32_t total = 0, ovrCount = 0;
char line[32]; int lineLen = 0;

// ---------------- software SPI (identical to the main sketch) ----------------
uint8_t spiByte(uint8_t out) {
  uint8_t in = 0;
  for (int i = 7; i >= 0; i--) {
    digitalWrite(PIN_MOSI, (out >> i) & 1);
    digitalWrite(PIN_SCK, HIGH);
    in = (in << 1) | (digitalRead(PIN_MISO) & 1);
    digitalWrite(PIN_SCK, LOW);
  }
  return in;
}
uint8_t readReg(uint8_t r) {
  digitalWrite(PIN_CS, LOW); spiByte((r << 1) | 1);
  uint8_t v = spiByte(0); digitalWrite(PIN_CS, HIGH); return v;
}
void writeReg(uint8_t r, uint8_t v) {
  digitalWrite(PIN_CS, LOW); spiByte((r << 1) | 0); spiByte(v); digitalWrite(PIN_CS, HIGH);
}
void readBurst(uint8_t r, uint8_t *b, uint8_t n) {
  digitalWrite(PIN_CS, LOW); spiByte((r << 1) | 1);
  for (uint8_t i = 0; i < n; i++) b[i] = spiByte(0);
  digitalWrite(PIN_CS, HIGH);
}
int32_t to20(uint8_t a, uint8_t b, uint8_t c) {
  int32_t v = ((int32_t)a << 12) | ((int32_t)b << 4) | (c >> 4);
  if (v & 0x80000) v |= 0xFFF00000;
  return v;
}

bool adxlInit() {
  pinMode(PIN_CS, OUTPUT); digitalWrite(PIN_CS, HIGH);
  pinMode(PIN_SCK, OUTPUT); digitalWrite(PIN_SCK, LOW);
  pinMode(PIN_MOSI, OUTPUT); pinMode(PIN_MISO, INPUT);
  if (readReg(REG_DEVID_AD) != 0xAD) return false;
  writeReg(REG_RESET, 0x52); delay(10);
  writeReg(REG_RANGE, RANGE_2G);
  writeReg(REG_FILTER, ODR_1000HZ);     // ODR 1000 Hz (internal LPF at ODR/4 = 250 Hz)
  writeReg(REG_POWER_CTL, 0x00); delay(10);   // measurement mode
  return true;
}

// empty the FIFO without sending (used on START to drop stale data)
void flushFifo() {
  uint8_t b[3];
  for (int n = readReg(REG_FIFO_ENTRIES) & 0x7F; n > 0; n--) readBurst(REG_FIFO_DATA, b, 3);
}

// read every complete x,y,z set waiting in the FIFO and send it
void drainFifo() {
  if (readReg(REG_STATUS) & 0x04) {     // FIFO_OVR: sensor lost data
    ovrCount++;
    Serial.println("#OVR");
  }
  int entries = readReg(REG_FIFO_ENTRIES) & 0x7F;   // 3 entries per sample
  while (entries >= 3) {
    uint8_t b[9];
    readBurst(REG_FIFO_DATA, b, 3);
    entries--;
    if ((b[2] & 0x01) == 0) continue;   // not an X entry -> resync on next X marker
    readBurst(REG_FIFO_DATA, b + 3, 6);
    entries -= 2;
    char out[40];
    snprintf(out, sizeof(out), "%ld,%ld,%ld",
             (long)to20(b[0], b[1], b[2]), (long)to20(b[3], b[4], b[5]),
             (long)to20(b[6], b[7], b[8]));
    Serial.println(out);
    total++;
    if (total % BLOCK == 0) {
      Serial.print("#B,"); Serial.print(total); Serial.print(","); Serial.println(ovrCount);
    }
  }
}

void parseLine(const char *s) {
  if (!strcmp(s, "START")) {
    if (!haveSensor) { Serial.println("#ERR no sensor"); return; }
    flushFifo(); readReg(REG_STATUS);    // clear old overflow flag
    total = 0; ovrCount = 0; streaming = true;
    Serial.println("#STARTED fs=1000 lsb_per_g=256000");
  } else if (!strcmp(s, "STOP")) {
    streaming = false;
    Serial.print("#STOPPED,"); Serial.print(total); Serial.print(","); Serial.println(ovrCount);
  } else if (!strcmp(s, "INFO")) {
    Serial.println(haveSensor ? "#INFO ADXL355 OK fs=1000 range=2g" : "#INFO ADXL355 NOT FOUND");
  }
}

void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { line[lineLen] = 0; parseLine(line); lineLen = 0; }
    else if (c != '\r' && lineLen < (int)sizeof(line) - 1) line[lineLen++] = c;
  }
}

void setup() {
  Serial.begin(921600);                 // USB CDC: the number is ignored, speed is USB
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) delay(10);
  haveSensor = adxlInit();
  Serial.println("#HELLO T114 VIBE RECORDER v1");
  Serial.println(haveSensor ? "#INFO ADXL355 OK fs=1000 range=2g" : "#INFO ADXL355 NOT FOUND");
}

void loop() {
  pollSerial();
  if (streaming) drainFifo();
}
