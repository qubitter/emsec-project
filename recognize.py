# Model: https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip (unzip next to this file)
import json
import queue
import threading
import time
import numpy as np
import serial
from scipy.signal import lfilter
from vosk import Model, KaldiRecognizer, SetLogLevel

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200
SAMPLES = 8192
FS = 50_000                # Vosk resamples to 16 kHz internally
MIC_GAIN = 1.0
MODEL = 'vosk-model-small-en-us-0.15'
PHRASES = ['forward', 'backward', 'turn left', 'turn right', 'stop']

SYNC = b'\xff\xaa'
PACKET = len(SYNC) + SAMPLES * 2

try:
    # exclusive: fail loudly if another process (an old run, a serial monitor) already has the port
    ser = serial.Serial(PORT, BAUDRATE, timeout=1, exclusive=True)
except serial.SerialException as e:
    raise SystemExit(f'Cannot open {PORT}: {e}\nIs another program using it? Check with: fuser -v {PORT}')
ser.reset_input_buffer()
bad_packets = 0                                   # false syncs rejected so far

def read_packets():
    """Yield each packet from the Teensy as float32 ADC counts, resyncing after any corruption.

    0xFF 0xAA also occurs inside the audio (a small negative sample followed by one whose low byte is
    0xAA), so a header alone can't be trusted. A real packet only holds 12-bit values (-2048..2047);
    one read from a false header is out of step by a byte and almost always breaks that range.
    """
    global bad_packets
    buf = bytearray()
    while True:
        buf += ser.read(max(1, min(ser.in_waiting, 1 << 16)))   # whatever has arrived, in bulk
        while True:
            i = buf.find(SYNC)
            if i < 0:
                del buf[:-1]                      # keep a trailing 0xFF that may start the next header
                break
            if len(buf) < i + PACKET:
                del buf[:i]
                break                             # wait for the rest of this packet
            x = np.frombuffer(bytes(buf[i + len(SYNC):i + PACKET]), '<i2')
            if x.min() < -2048 or x.max() > 2047:
                bad_packets += 1
                del buf[:i + 1]                   # false header: look for the next one
                continue
            del buf[:i + PACKET]
            yield x.astype(np.float32)

SetLogLevel(-1)                                   # silence Kaldi's logging
print(f'Loading {MODEL}...', flush=True)
model = Model(MODEL)
STATUS_SECONDS = 5         # how often listen() prints a status line

BASELINE_ALPHA = 0.01      # per packet; the DC baseline follows slow drift (~16 s time constant)...
BASELINE_FOLLOW = 5        # ...but only drift smaller than this (ADC counts), so a sudden shift can't
                           # be absorbed into it
STARTUP_PACKETS = 12       # the first ~2 s set the reference DC level (keep lasers off the mic then!)

def listen():
    """Stream the mic into Vosk. Yields (text, final, words, stats) once per packet (~0.16 s).

    `text` is Vosk's best guess so far for the current utterance (final=False), or its final answer
    once the utterance ends (final=True). It only contains PHRASES words or '[unk]'. On a final
    answer, `words` lists (word, confidence 0..1); otherwise it is empty. `stats` describes this
    packet's raw signal, in ADC counts:
      peak     loudest sample after removing the DC offset
      lf       how far the packet's average level is from its baseline; speech and sound average
               out to ~0 over a packet, so a shift means something else is acting on the mic (a
               laser's steady light component does this)
      drift    how far the baseline itself has moved since startup, which catches a shift that
               was ramped up slowly enough for the baseline to follow
      clipped  True if any sample hit the ADC's limits
    A background thread reads the serial port nonstop, so no audio is lost while Vosk is busy.
    """
    rec = KaldiRecognizer(model, FS, json.dumps(PHRASES + ['[unk]']))
    rec.SetWords(True)                                # per-word confidences in final results
    packets = queue.Queue()

    def reader():
        for p in read_packets():
            packets.put(p)

    ser.reset_input_buffer()
    threading.Thread(target=reader, daemon=True).start()
    dc = np.zeros(1)                                  # DC-blocker state, carried across packets
    baseline, reference, means = None, None, []
    print(f'Listening on {PORT}; say: {", ".join(PHRASES)}', flush=True)
    count, loudest, max_lf, since = 0, 0.0, 0.0, time.time()
    while True:
        try:
            x = packets.get(timeout=STATUS_SECONDS)
        except queue.Empty:
            print(f'WARNING: no audio from {PORT} in {STATUS_SECONDS} s ({bad_packets} bad packets so far); '
                  f'is the Teensy streaming, and is anything else reading {PORT}?', flush=True)
            continue
        mean = float(x.mean())
        if reference is None:                         # still learning the startup DC level
            means.append(mean)
            baseline = float(np.median(means))
            if len(means) == STARTUP_PACKETS:
                reference = baseline
        elif abs(mean - baseline) < BASELINE_FOLLOW:
            baseline += BASELINE_ALPHA * (mean - baseline)
        y, dc = lfilter([1, -1], [1, -0.999], x, zi=dc)   # remove the ADC's DC offset (~8 Hz high-pass)
        stats = {'peak': float(abs(y).max()), 'lf': abs(mean - baseline),
                 'drift': 0.0 if reference is None else abs(baseline - reference),
                 'clipped': bool(x.min() <= -2048 or x.max() >= 2047)}
        count += 1
        loudest, max_lf = max(loudest, stats['peak']), max(max_lf, stats['lf'])
        if time.time() - since >= STATUS_SECONDS:     # expect ~6.1 packets/s (50 kHz / 8192)
            print(f'[status] {count / (time.time() - since):.1f} packets/s (expect 6.1), loudest {loudest:.0f} '
                  f'ADC counts, max lf {max_lf:.1f}, drift {stats["drift"]:.1f}, {bad_packets} bad packets so far', flush=True)
            count, loudest, max_lf, since = 0, 0.0, 0.0, time.time()
        pcm = np.clip(y * 16 * MIC_GAIN, -32768, 32767).astype('<i2')   # 12-bit -> 16-bit; TODO adjust gain
        if rec.AcceptWaveform(pcm.tobytes()):
            r = json.loads(rec.Result())
            yield r['text'], True, [(w['word'], w['conf']) for w in r.get('result', [])], stats
        else:
            yield json.loads(rec.PartialResult())['partial'], False, [], stats

if __name__ == '__main__':
    try:
        last = None
        for text, final, words, stats in listen():
            if final and text:
                print(f'>> [peak {stats["peak"]:4.0f}] {words}')
            elif not final and text and text != last:
                print(f'.. [peak {stats["peak"]:4.0f}] {text}')
            last = None if final else text
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
