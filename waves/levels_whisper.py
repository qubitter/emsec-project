import sys, wave, numpy as np
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter
from transformers import WhisperFeatureExtractor, WhisperTokenizer
S = sys.argv[1]
it = Interpreter('/home/eulalia/Documents/schoolwork/emsec/project/whisper_tiny_30s_i8.tflite', num_threads=4)
enc_r, dec_r = it.get_signature_runner('encode'), it.get_signature_runner('decode')
fe = WhisperFeatureExtractor.from_pretrained('openai/whisper-tiny'); tk = WhisperTokenizer.from_pretrained('openai/whisper-tiny')
MASK = np.triu(np.full((128, 128), -np.inf, np.float32), 1)[None, None]
prefix = [50361] + tk.encode(' Forward. Back. Left. Right. Stop.', add_special_tokens=False) + [50258, 50259, 50359, 50363]
def tr(a):
    enc = enc_r(args_0=fe(a, sampling_rate=16000, return_tensors='np').input_features)['output_0']
    t = list(prefix)
    while len(t) < len(prefix) + 16:
        b = np.zeros((1, 128), np.int32); b[0, :len(t)] = t
        n = int(np.argmax(dec_r(args_0=enc, args_1=b, args_2=MASK)['output_0'][0, len(t) - 1]))
        if n == 50257: break
        t.append(n)
    return tk.decode(t[len(prefix):], skip_special_tokens=True).strip()
def clip(name, peak):
    w = wave.open(f'{S}/{name}.wav'); fs = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    x = resample_poly(x, 16000, fs); x = x / np.abs(x).max() * peak
    x = np.pad(x, (8000, 48000 - len(x) - 8000)); x = np.round(x * 2048) / 2048
    return (x + np.random.randn(len(x)) * 1.5 / 2048).astype(np.float32)
for peak in [0.1, 0.03, 0.01, 0.005, 0.002]:
    print(f'peak {peak} (~{peak*2048:.0f} ADC counts):', [tr(clip(n, peak)) for n in ['Goforward', 'Stop', 'Turnleft']])
print('silence:', tr((np.random.randn(48000) * 1.5 / 2048).astype(np.float32)))
