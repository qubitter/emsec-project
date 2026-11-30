# Model: https://huggingface.co/litert-community/wav2vec2-keyword-spotting (w2v2_frontend_fp16.tflite + w2v2_head_fp16.tflite)
import collections
import os
import threading
import time
import numpy as np
import serial
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200          
SAMPLES = 8192             
FS = 50_000                
MIC_GAIN = 1.0
SILENCE_PEAK = 20          # ADC counts; quieter windows count as silence (the model misfires on near-silence)
FRONTEND = 'w2v2_frontend_fp16.tflite'
HEAD = 'w2v2_head_fp16.tflite'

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

def prepare(x):
    x = (x - x.mean()) / 2048.0                    # 12-bit ADC centered at 0 -> [-1, 1]
    x = np.clip(x * MIC_GAIN, -1.0, 1.0)               # TODO adjust gain as needed
    return resample_poly(x, 8, 25).astype(np.float32)  # 50 kHz -> 16 kHz

def sliding_windows(window, hop):
    """Yield the most recent `window` seconds of audio, each `hop` seconds of new audio.

    A background thread reads the serial port nonstop, so no audio is lost while the caller is
    busy classifying. If the caller is slower than `hop`, it gets the newest window instead.
    """
    n_window = int(np.ceil(window * FS / SAMPLES))      # in packets
    n_hop = max(1, int(round(hop * FS / SAMPLES)))
    packets = collections.deque(maxlen=n_window)
    count = [0]                                          # packets received so far
    lock = threading.Lock()

    def reader():
        while True:
            p = read_packet()
            if p is not None:
                with lock:
                    packets.append(p)
                    count[0] += 1

    ser.reset_input_buffer()
    threading.Thread(target=reader, daemon=True).start()
    seen = 0
    while True:
        while count[0] < max(seen + n_hop, n_window):
            time.sleep(0.01)
        with lock:
            seen = count[0]
            x = np.concatenate(packets)
        yield prepare(x)

frontend = Interpreter(FRONTEND, num_threads=os.cpu_count())   # default is 1 thread
head = Interpreter(HEAD, num_threads=os.cpu_count())
frontend.allocate_tensors()
head.allocate_tensors()

CLIP = 16000                          # model input: 1 s of raw 16 kHz audio
LABELS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go', '_unknown_', '_silence_']

def classify(audio16k):
    """Return the keyword heard in the newest 1 s of audio (or '_silence_' / '_unknown_')."""
    x = np.zeros((1, CLIP), np.float32)
    audio16k = audio16k[-CLIP:]
    if abs(audio16k).max() * 2048 / MIC_GAIN < SILENCE_PEAK:
        return '_silence_'
    x[0, :len(audio16k)] = audio16k
    frontend.set_tensor(frontend.get_input_details()[0]['index'], x)
    frontend.invoke()
    head.set_tensor(head.get_input_details()[0]['index'],
                    frontend.get_tensor(frontend.get_output_details()[0]['index']))
    head.invoke()
    return LABELS[int(np.argmax(head.get_tensor(head.get_output_details()[0]['index'])[0]))]

if __name__ == '__main__':
    try:
        for audio in sliding_windows(1.0, 0.25):
            label = classify(audio)
            if label != '_silence_':
                print('>>', label)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
