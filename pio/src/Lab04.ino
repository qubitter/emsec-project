// Streams two ADMP401 microphones to the Pi over USB serial.
//
// Wiring: mic 1 OUT -> A0 (pin 14), mic 2 OUT -> A1 (pin 15); both mics on 3.3 V and GND.
//
// Packet: 0xFF 0xAB, then bufferSize frames of int16 little-endian samples, interleaved
// (mic 1, mic 2, mic 1, mic 2, ...), each centered on 0 (-2048..2047). The old one-mic firmware
// sent 0xFF 0xAA and one sample per frame; the Pi accepts both.
const int micPins[] = {A0, A1};
const int channels = sizeof(micPins) / sizeof(micPins[0]);
const int sampleRate = 50000;          // frames per second (each frame = one sample per mic)
const int bufferSize = 8192;           // frames per packet
int16_t buffer[bufferSize * channels];

volatile int bufPos = 0;               // frames filled so far
volatile bool bufferFull = false;
IntervalTimer myTimer;

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogReadAveraging(1);

  // Start timer immediately
  myTimer.begin(sampleISR, 1000000.0 / sampleRate);
}

void sampleISR() {
  if (!bufferFull && bufPos < bufferSize) {
    // The two reads are a few microseconds apart, well under one 20 us sample period.
    for (int c = 0; c < channels; c++) {
      buffer[bufPos * channels + c] = analogRead(micPins[c]) - 2048;
    }
    if (++bufPos >= bufferSize) {
      bufferFull = true;
    }
  }
}

void loop() {
  if (bufferFull) {
    // Send sync bytes; 0xAB marks the two-mic, interleaved format
    uint8_t sync[2] = {0xFF, 0xAB};
    Serial.write(sync, 2);

    // Send buffer
    Serial.write((uint8_t*)buffer, sizeof(buffer));

    // Reset
    bufPos = 0;
    bufferFull = false;
  }
}
