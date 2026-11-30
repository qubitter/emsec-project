import sys, wave, numpy as np, serial
from scipy.signal import resample_poly
serial.Serial = lambda *a, **k: type('F', (), {'reset_input_buffer': lambda s: None})()
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import recognize as R
S = sys.argv[1]
def clip(name, peak):
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    x = resample_poly(x, 16000, fs); x = x / np.abs(x).max() * peak
    x = np.pad(x, (8000, 48000 - len(x) - 8000))
    x = np.round(x * 2048) / 2048                      # 12-bit ADC quantization
    return (x + np.random.randn(len(x)) * 1.5 / 2048).astype(np.float32)   # ~1.5 counts of noise
for peak in [0.7, 0.1, 0.03, 0.01]:
    print(f'peak {peak} (~{peak*2048:.0f} ADC counts):', [R.transcribe(clip(n, peak), 16) for n in ['Goforward', 'Stop', 'Turnleft']])
print('--- very quiet, raw')
for peak in [0.005, 0.002]:
    print(f'peak {peak} (~{peak*2048:.0f} ADC counts):', [R.transcribe(clip(n, peak), 16) for n in ['Goforward', 'Stop', 'Turnleft']])
print('--- peak-normalized to 0.5')
norm = lambda x: x * (0.5 / max(np.abs(x).max(), 1e-6))
for peak in [0.1, 0.03, 0.01, 0.005, 0.002]:
    print(f'peak {peak} (~{peak*2048:.0f} ADC counts):', [R.transcribe(norm(clip(n, peak)), 16) for n in ['Goforward', 'Stop', 'Turnleft']])
silence = (np.random.randn(48000) * 1.5 / 2048).astype(np.float32)
print('silence raw:', R.transcribe(silence, 16), '| normalized:', R.transcribe(norm(silence), 16))
