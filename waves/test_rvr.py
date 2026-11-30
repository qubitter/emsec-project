import sys, io, types, wave, numpy as np, serial
from scipy.signal import resample_poly
S = sys.argv[1]
words = ['Goforward', 'Turnleft', 'Stop', 'Back', 'Turnright', 'Stop']
stream = b''
for name in words:
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    x = resample_poly(x, 50000, fs); x = x / np.abs(x).max() * 1500
    x = np.pad(x, (5000, 2 * 50000 - len(x) - 5000 + 8192))    # one 2 s window per word
    for i in range(0, 2 * 50000 + 8192 - 8191, 8192):
        stream += b'\xFF\xAA' + x[i:i+8192].astype('<i2').tobytes()
class Fake:
    def __init__(s, *a, **k): s.b = io.BytesIO(stream)
    def read(s, n):
        d = s.b.read(n)
        if not d: raise KeyboardInterrupt
        return d
    def reset_input_buffer(s): pass
    def close(s): pass
serial.Serial = Fake
class FakeRvr:
    def __getattr__(s, name): return lambda *a, **k: print('RVR', name, k)
sys.modules['sphero_sdk'] = types.SimpleNamespace(SpheroRvrObserver=FakeRvr)
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import runpy; runpy.run_path('/home/eulalia/Documents/schoolwork/emsec/project/rvr_voice.py', run_name='__main__')
