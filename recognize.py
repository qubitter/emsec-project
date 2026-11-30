# Model: https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip (unzip next to this file)
import json
import queue
import threading
import time
import numpy as np
import serial
from scipy.signal import lfilter
from vosk import Model, KaldiRecognizer, SetLogLevel

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200
SAMPLES = 8192
FS = 50_000                # Vosk resamples to 16 kHz internally
MIC_GAIN = 1.0
MODEL = 'vosk-model-small-en-us-0.15'
PHRASES = ['forward', 'backward', 'turn left', 'turn right', 'stop']

ser = serial.Serial(PORT, BAUDRATE, timeout=1)
ser.reset_input_buffer()

def read_packet():
    while True:                                   # sync on 0xFF 0xAA
        b = ser.read(1)
        if b and b[0] == 0xFF:
            b = ser.read(1)
            if b and b[0] == 0xAA:
                break
    data = ser.read(SAMPLES * 2)
    if len(data) != SAMPLES * 2:
        return None
    return np.frombuffer(data, '<i2').astype(np.float32)

SetLogLevel(-1)                                   # silence Kaldi's logging
print(f'Loading {MODEL}...', flush=True)
model = Model(MODEL)
STATUS_SECONDS = 5         # how often listen() prints a status line

def listen():
    """Stream the mic into Vosk. Yields (text, final, peak) once per packet (~0.16 s).

    `text` is Vosk's best guess so far for the current utterance (final=False), or its final answer
    once the utterance ends (final=True). It only contains PHRASES words or '[unk]'. `peak` is the
    loudest sample in the packet, in ADC counts. A background thread reads the serial port nonstop,
    so no audio is lost while Vosk is busy.
    """
    rec = KaldiRecognizer(model, FS, json.dumps(PHRASES + ['[unk]']))
    packets = queue.Queue()

    def reader():
        while True:
            p = read_packet()
            if p is not None:
                packets.put(p)

    ser.reset_input_buffer()
    threading.Thread(target=reader, daemon=True).start()
    dc = np.zeros(1)                                  # DC-blocker state, carried across packets
    print(f'Listening on {PORT}; say: {", ".join(PHRASES)}', flush=True)
    count, loudest, since = 0, 0.0, time.time()
    while True:
        try:
            x = packets.get(timeout=STATUS_SECONDS)
        except queue.Empty:
            print(f'WARNING: no audio from {PORT} in {STATUS_SECONDS} s; is the Teensy streaming? '
                  f'(bytes waiting: {ser.in_waiting})', flush=True)
            continue
        y, dc = lfilter([1, -1], [1, -0.999], x, zi=dc)   # remove the ADC's DC offset (~8 Hz high-pass)
        peak = float(abs(y).max())
        count += 1
        loudest = max(loudest, peak)
        if time.time() - since >= STATUS_SECONDS:     # expect ~6.1 packets/s (50 kHz / 8192)
            print(f'[status] {count / (time.time() - since):.1f} packets/s, loudest {loudest:.0f} ADC counts',
                  flush=True)
            count, loudest, since = 0, 0.0, time.time()
        pcm = np.clip(y * 16 * MIC_GAIN, -32768, 32767).astype('<i2')   # 12-bit -> 16-bit; TODO adjust gain
        if rec.AcceptWaveform(pcm.tobytes()):
            yield json.loads(rec.Result())['text'], True, peak
        else:
            yield json.loads(rec.PartialResult())['partial'], False, peak

if __name__ == '__main__':
    try:
        last = None
        for text, final, peak in listen():
            if final and text:
                print(f'>> [peak {peak:4.0f}] {text}')
            elif not final and text and text != last:
                print(f'.. [peak {peak:4.0f}] {text}')
            last = None if final else text
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
