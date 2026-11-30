const int micPin = A0;
const int sampleRate = 50000;  
const int bufferSize = 8192;
int16_t buffer[bufferSize];

volatile int bufPos = 0;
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
    buffer[bufPos++] = analogRead(micPin) - 2048;
    if (bufPos >= bufferSize) {
      bufferFull = true;
    }
  }
}

void loop() {
  if (bufferFull) {
    // Send sync bytes
    uint8_t sync[2] = {0xFF, 0xAA};
    Serial.write(sync, 2);
    
    // Send buffer
    Serial.write((uint8_t*)buffer, bufferSize * sizeof(int16_t));
    
    // Reset
    bufPos = 0;
    bufferFull = false;
  }
}