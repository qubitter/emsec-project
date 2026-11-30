# Model: https://huggingface.co/litert-community/moonshine-tiny/resolve/main/moonshine_tiny_5s_i8.tflite
import collections
import os
import threading
import time
import numpy as np
import serial
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter
from tokenizers import Tokenizer

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200          
SAMPLES = 8192             
FS = 50_000                
MIC_GAIN = 1.0
RECORD_SECONDS = 5          # the model takes at most 5 s
MODEL = 'moonshine_tiny_5s_i8.tflite'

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

def record(seconds):
    chunks = []
    ser.reset_input_buffer()                       # drop audio that queued up while we were busy
    while len(chunks) * SAMPLES < seconds * FS:
        p = read_packet()
        if p is not None:
            chunks.append(p)
    return prepare(np.concatenate(chunks))

def sliding_windows(window, hop):
    """Yield the most recent `window` seconds of audio, each `hop` seconds of new audio.

    A background thread reads the serial port nonstop, so no audio is lost while the caller is
    busy transcribing. If the caller is slower than `hop`, it gets the newest window instead.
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

interp = Interpreter(MODEL, num_threads=os.cpu_count())   # default is 1 thread
encode = interp.get_signature_runner('encode')
decode = interp.get_signature_runner('decode')
tokenizer = Tokenizer.from_pretrained('UsefulSensors/moonshine-tiny')

WINDOW = 80000                        # model input: 5 s of raw 16 kHz audio, zero-padded
MAX_TOKENS = 64
MASK = np.triu(np.full((MAX_TOKENS, MAX_TOKENS), -np.inf, np.float32), 1)[None, None]
START, EOS = 1, 2

def transcribe(audio16k, max_new_tokens=MAX_TOKENS):
    buf = np.zeros((1, WINDOW), np.float32)
    audio16k = audio16k[-WINDOW:]                     # keep the newest 5 s
    buf[0, :len(audio16k)] = audio16k
    enc = encode(args_0=buf)['output_0']
    tokens = [START]
    while len(tokens) < min(MAX_TOKENS, 1 + max_new_tokens):
        t = np.zeros((1, MAX_TOKENS), np.int32)
        t[0, :len(tokens)] = tokens
        logits = decode(args_0=enc, args_1=t, args_2=MASK)['output_0']
        nxt = int(np.argmax(logits[0, len(tokens) - 1]))
        if nxt == EOS:
            break
        tokens.append(nxt)
    return tokenizer.decode(tokens[1:]).strip()

if __name__ == '__main__':
    try:
        while True:
            print(f'Recording {RECORD_SECONDS} s...')
            print('>>', transcribe(record(RECORD_SECONDS)))
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
