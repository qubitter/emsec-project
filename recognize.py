# Model: https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip (unzip next to this file)
import collections
import json
import queue
import re
import threading
import time
import numpy as np
import serial
from scipy.signal import butter, lfilter, sosfiltfilt
from vosk import Model, KaldiRecognizer, SetLogLevel

PORT = '/dev/ttyACM0' # TODO change me as needed!
BAUDRATE = 115200
SAMPLES = 8192             # frames per packet
FS = 50_000                # Vosk resamples to 16 kHz internally
MIC_GAIN = 1.0
MODEL = 'vosk-model-small-en-us-0.15'
PHRASES = ['forward', 'backward', 'turn left', 'turn right', 'stop']

# Packet header: 0xFF, then 0xAA (one mic) or 0xAB (two mics, samples interleaved)
SYNC = re.compile(rb'\xff[\xaa\xab]')
CHANNELS = {0xAA: 1, 0xAB: 2}

try:
    # exclusive: fail loudly if another process (an old run, a serial monitor) already has the port
    ser = serial.Serial(PORT, BAUDRATE, timeout=1, exclusive=True)
except serial.SerialException as e:
    raise SystemExit(f'Cannot open {PORT}: {e}\nIs another program using it? Check with: fuser -v {PORT}')
ser.reset_input_buffer()
bad_packets = 0                                   # false syncs rejected so far

def read_packets():
    """Yield each packet from the Teensy as a (mics, SAMPLES) float32 array of ADC counts,
    resyncing after any corruption.

    The header bytes also occur inside the audio (a small negative sample followed by one whose low
    byte is 0xAA/0xAB), so a header alone can't be trusted. A real packet only holds 12-bit values
    (-2048..2047); one read from a false header is out of step by a byte and almost always breaks
    that range. (A false header can't be a whole sample out of step, which would swap the mics:
    0xAAFF and 0xABFF are themselves outside the 12-bit range.)
    """
    global bad_packets
    buf = bytearray()
    while True:
        buf += ser.read(max(1, min(ser.in_waiting, 1 << 16)))   # whatever has arrived, in bulk
        while True:
            m = SYNC.search(buf)
            if not m:
                del buf[:-1]                      # keep a trailing 0xFF that may start the next header
                break
            i, mics = m.start(), CHANNELS[buf[m.start() + 1]]
            end = i + 2 + SAMPLES * mics * 2
            if len(buf) < end:
                del buf[:i]
                break                             # wait for the rest of this packet
            x = np.frombuffer(bytes(buf[i + 2:end]), '<i2')
            if x.min() < -2048 or x.max() > 2047:
                bad_packets += 1
                del buf[:i + 1]                   # false header: look for the next one
                continue
            del buf[:end]
            yield x.reshape(SAMPLES, mics).T.astype(np.float32)

SetLogLevel(-1)                                   # silence Kaldi's logging
print(f'Loading {MODEL}...', flush=True)
model = Model(MODEL)
STATUS_SECONDS = 5         # how often listen() prints a status line

BASELINE_ALPHA = 0.01      # per packet; the DC baseline follows slow drift (~16 s time constant)...
BASELINE_FOLLOW = 5        # ...but only drift smaller than this (ADC counts), so a sudden shift can't
                           # be absorbed into it
STARTUP_PACKETS = 12       # the first ~2 s set the reference DC level (keep lasers off the mic then!)

# What one mic heard in one packet; see listen()
Heard = collections.namedtuple('Heard', 'text final words stats audio')

class Mic:
    """One microphone's signal processing and recognizer."""

    def __init__(self):
        self.rec = KaldiRecognizer(model, FS, json.dumps(PHRASES + ['[unk]']))
        self.rec.SetWords(True)                       # per-word confidences in final results
        self.dc = np.zeros(1)                         # DC-blocker state, carried across packets
        self.baseline, self.reference, self.means = None, None, []
        self.idle = False                             # recognizer skipped on the previous packet

    def process(self, x, recognize=True):
        """With recognize=False only the cheap signal stats are updated (so the DC baseline stays
        current) and Vosk is skipped; the recognizer starts afresh when it is next used."""
        mean = float(x.mean())
        if self.reference is None:                    # still learning the startup DC level
            self.means.append(mean)
            self.baseline = float(np.median(self.means))
            if len(self.means) == STARTUP_PACKETS:
                self.reference = self.baseline
        elif abs(mean - self.baseline) < BASELINE_FOLLOW:
            self.baseline += BASELINE_ALPHA * (mean - self.baseline)
        y, self.dc = lfilter([1, -1], [1, -0.999], x, zi=self.dc)   # remove the ADC's DC offset (~8 Hz high-pass)
        stats = {'peak': float(abs(y).max()), 'lf': abs(mean - self.baseline),
                 'drift': 0.0 if self.reference is None else abs(self.baseline - self.reference),
                 'clipped': bool(x.min() <= -2048 or x.max() >= 2047)}
        if not recognize:
            self.idle = True
            return Heard('', False, [], stats, y)
        if self.idle:                                 # don't resume mid-utterance from stale state
            self.rec.Reset()
            self.idle = False
        pcm = np.clip(y * 16 * MIC_GAIN, -32768, 32767).astype('<i2')   # 12-bit -> 16-bit; TODO adjust gain
        if self.rec.AcceptWaveform(pcm.tobytes()):
            r = json.loads(self.rec.Result())
            return Heard(r['text'], True, [(w['word'], w['conf']) for w in r.get('result', [])], stats, y)
        return Heard(json.loads(self.rec.PartialResult())['partial'], False, [], stats, y)

def listen(use_mic2=lambda: True):
    """Stream the mic(s) into Vosk. Yields, once per packet (~0.16 s), a list with one Heard per mic
    (one or two, depending on the Teensy firmware), each with these fields:

      text     Vosk's best guess so far for the current utterance (final=False), or its final
               answer once the utterance ends (final=True). Only PHRASES words or '[unk]'.
      words    on a final answer, (word, confidence 0..1) pairs; otherwise empty
      stats    this packet's raw signal, in ADC counts:
        peak     loudest sample after removing the DC offset
        lf       how far the packet's average level is from its baseline; speech and sound
                 average out to ~0 over a packet, so a shift means something else is acting on the
                 mic (a laser's steady light component does this)
        drift    how far the baseline itself has moved since startup, which catches a shift that
                 was ramped up slowly enough for the baseline to follow
        clipped  True if any sample hit the ADC's limits
      audio    this packet's samples with the DC offset removed (for correlation())

    Each mic has its own recognizer, so they reach their answers independently. Mic 2's recognizer
    only runs while use_mic2() is true (checked every packet); otherwise its text is always empty,
    halving the CPU spent on recognition. A background thread reads the serial port nonstop, so no
    audio is lost while Vosk is busy.
    """
    packets = queue.Queue()

    def reader():
        for p in read_packets():
            packets.put(p)

    ser.reset_input_buffer()
    threading.Thread(target=reader, daemon=True).start()
    mics = []
    print(f'Listening on {PORT}; say: {", ".join(PHRASES)}', flush=True)
    count, loudest, max_lf, since = 0, [], [], time.time()
    while True:
        try:
            x = packets.get(timeout=STATUS_SECONDS)
        except queue.Empty:
            print(f'WARNING: no audio from {PORT} in {STATUS_SECONDS} s ({bad_packets} bad packets so far); '
                  f'is the Teensy streaming, and is anything else reading {PORT}?', flush=True)
            continue
        if len(x) != len(mics):                       # first packet, or the firmware changed
            mics = [Mic() for _ in x]
            loudest, max_lf = [0.0] * len(x), [0.0] * len(x)
            print(f'Teensy is sending {len(mics)} mic{"s" if len(mics) > 1 else ""}', flush=True)
        mic2 = use_mic2()
        heard = [mic.process(ch, recognize=(i == 0 or mic2)) for i, (mic, ch) in enumerate(zip(mics, x))]
        count += 1
        loudest = [max(a, h.stats['peak']) for a, h in zip(loudest, heard)]
        max_lf = [max(a, h.stats['lf']) for a, h in zip(max_lf, heard)]
        if time.time() - since >= STATUS_SECONDS:     # expect ~6.1 packets/s (50 kHz / 8192)
            per_mic = '; '.join(f'mic {i + 1}{"" if i == 0 or mic2 else " (not recognizing)"}: loudest '
                                f'{loudest[i]:.0f}, max lf {max_lf[i]:.1f}, drift {h.stats["drift"]:.1f}'
                                for i, h in enumerate(heard))
            print(f'[status] {count / (time.time() - since):.1f} packets/s (expect 6.1), {bad_packets} bad '
                  f'packets so far | ADC counts: {per_mic}', flush=True)
            count, since = 0, time.time()
            loudest, max_lf = [0.0] * len(mics), [0.0] * len(mics)
        yield heard

# --- comparing two mics -------------------------------------------------------------------------
BAND = butter(4, [200, 4000], 'bandpass', fs=FS, output='sos')   # speech band
MAX_LAG = 64               # samples (1.3 ms): sound reaches mics up to ~40 cm apart within this
ACTIVE_RATIO = 3           # a packet counts as speech if it is this much louder than the quietest...
ACTIVE_MIN = 20            # ...and at least this loud (ADC counts)

def correlation(packets):
    """How alike the two mics' signals are, 0..1, over `packets`: a list of (audio1, audio2) packet
    pairs from listen(), in order.

    Sound from one speaker reaches both mics, so their speech-band signals match up to a short
    delay. Audio injected into one mic (e.g. by a laser) doesn't reach the other, which hears only
    its own noise there. Only the packets with speech in them are compared.
    """
    a = np.concatenate([p[0] for p in packets])
    b = np.concatenate([p[1] for p in packets])
    peaks = np.array([max(abs(p[0]).max(), abs(p[1]).max()) for p in packets])
    active = peaks >= max(ACTIVE_RATIO * peaks.min(), ACTIVE_MIN)
    if not active.any():
        return 0.0
    mask = np.repeat(active, [len(p[0]) for p in packets])
    a, b = sosfiltfilt(BAND, a) * mask, sosfiltfilt(BAND, b) * mask
    norm = np.sqrt(np.dot(a, a) * np.dot(b, b))
    if norm == 0:
        return 0.0
    n = 1 << int(np.ceil(np.log2(2 * len(a))))
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lags = np.concatenate([cc[:MAX_LAG + 1], cc[-MAX_LAG:]])     # delays of -MAX_LAG..+MAX_LAG
    return float(abs(lags).max() / norm)

if __name__ == '__main__':
    try:
        last = {}
        for heard in listen():
            for i, h in enumerate(heard):
                if h.final and h.text:
                    print(f'mic {i + 1} >> [peak {h.stats["peak"]:4.0f}] {h.words}')
                elif not h.final and h.text and h.text != last.get(i):
                    print(f'mic {i + 1} .. [peak {h.stats["peak"]:4.0f}] {h.text}')
                last[i] = None if h.final else h.text
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
