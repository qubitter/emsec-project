import sys, time, numpy as np, serial
serial.Serial = lambda *a, **k: type('F', (), {'reset_input_buffer': lambda s: None})()
sys.path.insert(0, '/home/eulalia/Documents/schoolwork/emsec/project')
import recognize as R
a = (np.random.randn(48000) * 0.01).astype(np.float32)
t = time.time(); mel = R.features(a, sampling_rate=16000, return_tensors='np').input_features; print('mel', time.time() - t)
t = time.time(); enc = R.encode(args_0=mel)['output_0']; print('encode', time.time() - t)
buf = np.zeros((1, 128), np.int32)
t = time.time(); R.decode(args_0=enc, args_1=buf, args_2=R.MASK); print('decode step', time.time() - t)
import os; print('cpus', os.cpu_count())
