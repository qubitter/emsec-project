import sys, io, time, types, wave, _thread, numpy as np, serial
from scipy.signal import resample_poly
S = sys.argv[1]
FS = 50000
events = [(1.8, 'Goforward'), (3.85, 'Stop'), (5.8, 'Turnleft'), (7.9, 'Back'), (9.85, 'Stop')]  # all straddle old 2 s boundaries
x = np.zeros(int(13 * FS)) + np.random.randn(int(13 * FS)) * 3
for t, name in events:
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    y = resample_poly(y, FS, fs); y = y / np.abs(y).max() * 1500
    i = int(t * FS); x[i:i+len(y)] += y
    print(f'said {name!r} at {t:.2f}-{t+len(y)/FS:.2f} s')
stream = b''.join(b'\xFF\xAA' + x[i:i+8192].astype('<i2').tobytes() for i in range(0, len(x) - 8191, 8192))
PKT = 2 + 8192 * 2
class Fake:
    def __init__(s, *a, **k): s.b = io.BytesIO(stream); s.t0 = None
    def read(s, n):
        if s.t0 is None: s.t0 = time.time()
        due = s.t0 + (s.b.tell() // PKT) * 8192 / FS      # deliver at real-time rate
        if time.time() < due: time.sleep(due - time.time())
        d = s.b.read(n)
        if not d: _thread.interrupt_main(); time.sleep(99)
        return d
    def reset_input_buffer(s): pass
    def close(s): pass
serial.Serial = Fake
T0 = [None]
class FakeRvr:
    def __getattr__(s, name):
        def f(*a, **k):
            if name == 'drive_rc_si_units': print(f'  t={time.time()-T0[0]:5.2f}s RVR drive', k['linear_velocity'], k['yaw_angular_velocity'])
        return f
sys.modules['sphero_sdk'] = types.SimpleNamespace(SpheroRvrObserver=FakeRvr)
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import recognize
_orig = recognize.sliding_windows
def sw(*a):
    T0[0] = time.time()
    yield from _orig(*a)
recognize.sliding_windows = sw
import builtins; _p = builtins.print
builtins.print = lambda *a, **k: _p(f't={time.time()-T0[0]:5.2f}s', *a, **k) if T0[0] and a and str(a[0]).startswith('>>') else _p(*a, **k)
import runpy; runpy.run_path('/home/eulalia/Documents/schoolwork/emsec/project/rvr_voice.py', run_name='__main__')
