# Model: https://huggingface.co/litert-community/whisper-tiny/resolve/main/whisper_tiny_30s_i8.tflite
import collections
import os
import struct
import threading
import time
import numpy as np
import serial
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter
from transformers import WhisperFeatureExtractor, WhisperTokenizer

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200          
SAMPLES = 8192             
FS = 50_000                
MIC_GAIN = 1.0
RECORD_SECONDS = 5         
MODEL = 'whisper_tiny_30s_i8.tflite'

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
    return np.array(struct.unpack('<' + 'h' * SAMPLES, data), dtype=np.float32)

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
features = WhisperFeatureExtractor.from_pretrained('openai/whisper-tiny')
tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-tiny')

MAX_TOKENS = 128
MASK = np.triu(np.full((MAX_TOKENS, MAX_TOKENS), -np.inf, np.float32), 1)[None, None]
START = [50258, 50259, 50359, 50363]  # <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>
EOT = 50257
PREV = 50361                          # <|startofprev|>: text after it biases Whisper toward those words

def transcribe(audio16k, prompt='', max_new_tokens=MAX_TOKENS):
    mel = features(audio16k, sampling_rate=16000, return_tensors='np').input_features
    enc = encode(args_0=mel.astype(np.float32))['output_0']
    prefix = ([PREV] + tokenizer.encode(' ' + prompt, add_special_tokens=False) if prompt else []) + START
    tokens = list(prefix)
    while len(tokens) < min(MAX_TOKENS, len(prefix) + max_new_tokens):
        buf = np.zeros((1, MAX_TOKENS), np.int32)
        buf[0, :len(tokens)] = tokens
        logits = decode(args_0=enc, args_1=buf, args_2=MASK)['output_0']
        nxt = int(np.argmax(logits[0, len(tokens) - 1]))
        if nxt == EOT:
            break
        tokens.append(nxt)
    return tokenizer.decode(tokens[len(prefix):], skip_special_tokens=True).strip()

if __name__ == '__main__':
    try:
        while True:
            print(f'Recording {RECORD_SECONDS} s...')
            print('>>', transcribe(record(RECORD_SECONDS)))
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
