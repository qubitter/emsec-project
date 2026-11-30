import sys, time, wave, numpy as np, serial
from scipy.signal import resample_poly
serial.Serial = lambda *a, **k: type('F', (), {'reset_input_buffer': lambda s: None})()
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import recognize as R
from ai_edge_litert.interpreter import Interpreter
from tokenizers import Tokenizer
S = sys.argv[1]; THREADS = 4
W = Interpreter(R.MODEL, num_threads=THREADS); R.encode = W.get_signature_runner('encode'); R.decode = W.get_signature_runner('decode')
M = Interpreter('/home/eulalia/Documents/schoolwork/emsec/project/moonshine_tiny_5s_i8.tflite', num_threads=THREADS)
menc, mdec = M.get_signature_runner('encode'), M.get_signature_runner('decode')
tok = Tokenizer.from_file('/home/eulalia/Documents/schoolwork/emsec/project/moonshine_tokenizer.json')
MASK = np.triu(np.full((64, 64), -np.inf, np.float32), 1)[None, None]
def moon(a):
    buf = np.zeros((1, 80000), np.float32); buf[0, :len(a)] = a[:80000]
    st = menc(args_0=buf)['output_0']
    tokens = [1]
    while len(tokens) < 64:
        t = np.zeros((1, 64), np.int32); t[0, :len(tokens)] = tokens
        n = int(np.argmax(mdec(args_0=st, args_1=t, args_2=MASK)['output_0'][0, len(tokens) - 1]))
        if n == 2: break
        tokens.append(n)
    return tok.decode(tokens[1:]).strip()
def clip(name, scale=0.7):
    if name is None: return (np.random.randn(48000) * 0.003).astype(np.float32)
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    x = resample_poly(x, 16000, fs); x = x / np.abs(x).max() * scale
    return np.pad(x, (8000, 48000 - len(x) - 8000)).astype(np.float32)
P = 'Forward. Back. Left. Right. Stop.'
for n in ['Goforward', 'Turnleft', 'Stop', 'Back', 'Turnright', None]:
    a = clip(n)
    t = time.time(); w = R.transcribe(a, P, 16); tw = time.time() - t
    t = time.time(); m = moon(a); tm = time.time() - t
    print(f'{str(n):10} whisper {tw:4.2f}s {w!r:22} moonshine {tm:4.2f}s {m!r}')
