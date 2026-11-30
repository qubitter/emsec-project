import sys, wave, numpy as np, serial
from scipy.signal import resample_poly
serial.Serial = lambda *a, **k: type('F', (), {'reset_input_buffer': lambda s: None})()
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import recognize as R
S = sys.argv[1]
def clip(name, scale=0.7):
    if name is None: return (np.random.randn(32000) * 0.003).astype(np.float32)  # mic noise / silence
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    x = resample_poly(x, 16000, fs); x = x / np.abs(x).max() * scale
    return np.pad(x, (1600, 32000 - len(x) - 1600)).astype(np.float32)
base = list(R.START)
for prompt in ['', ' Forward. Back. Left. Right. Stop.']:
    R.START = ([50361] + R.tokenizer.encode(prompt, add_special_tokens=False) if prompt else []) + base
    print('PROMPT', repr(prompt))
    for n in ['Goforward', 'Turnleft', 'Stop', 'Back', 'Turnright', None, None]:
        print('  ', n, '->', repr(R.transcribe(clip(n))))
