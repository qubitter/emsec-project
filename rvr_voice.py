# Voice control for a Sphero RVR+: say "forward", "backward", "turn left", "turn right" or "stop".
# SDK: https://github.com/sphero-inc/sphero-sdk-raspberrypi-python
#
# Two modes harden recognition against injected audio, such as a laser modulated with speech aimed
# at a MEMS mic. One jumper cable selects them (see jumpers.py): from header pin 40 to pin 38 for
# strict, 36 for dual-mic, 37 for both; no cable for neither. "stop" from any mic is always obeyed.
#
# Strict mode: a moving command is only obeyed if the utterance is exactly one command,
# Vosk is sure of every word, and the raw signal shows no sign of tampering (clipping, or a shift in
# the mic's DC level, which a laser's steady light component causes but sound cannot).
#
# Dual-mic mode (needs the two-mic Teensy firmware): a moving command is only obeyed if
# both mics' recognizers heard the same command at about the same time, and the two signals match
# (a real voice reaches both mics; light aimed at one mic doesn't reach the other).
#
# Without dual-mic mode, mic 1 alone drives the robot and mic 2's speech isn't recognized at all.
import collections
import time
from sphero_sdk import SpheroRvrObserver
from sphero_sdk.observer.client.dal.serial_observer_port import SerialObserverPort
from recognize import listen, correlation, ser
from jumpers import ModeJumper, MODES, describe

SPEED = 0.3             # m/s, forward/backward
TURN_SPEED = 0.15       # m/s of each tread (in opposite directions) when turning in place
TIMEOUT_MS = 30000      # RVR stops on its own if it gets no command for this long (default is 2 s)
SWITCH_CHECK_SECONDS = 1    # how often the mode jumper is checked
STRICT_CONF = 0.95      # strict: minimum Vosk confidence for every word (real commands score ~1.0)
LF_LIMIT = 15           # strict: a DC-level shift (ADC counts) counts as tampering only if over this...
LF_RATIO = 0.2          # ...and over this fraction of the loudest sound at the time. In simulation,
                        # shouting gave <= 0.08 and every laser utterance had a packet >= 0.32;
                        # calibrate from "ratio up to" in [status]
DRIFT_LIMIT = 30        # strict: max slow DC drift since startup, ADC counts
AGREE_PACKETS = 8       # dual: both mics must finish the same command within this many packets (~1.3 s)
MIN_CORR = 0.4          # dual: minimum mic-to-mic correlation (0..1) over the utterance; calibrate
                        # from the "corr" printed for real commands
HISTORY_PACKETS = 40    # dual: audio kept for correlation (~6.5 s, longer than any command)

COMMANDS = {            # phrase: (left tread, right tread) m/s
    'stop':       (0, 0),
    'forward':    (SPEED, SPEED),
    'backward':   (-SPEED, -SPEED),
    'turn left':  (-TURN_SPEED, TURN_SPEED),
    'turn right': (TURN_SPEED, -TURN_SPEED),
}

# The SDK's serial thread (SerialObserverPort.__serial_rw) polls the RVR's UART in a loop with no
# pause. That uses a whole core and keeps Python's GIL nearly all the time, starving this program's
# own threads: the Teensy reader falls behind (the Teensy then drops data: bad packets) and so does
# recognition (fewer packets/s). Replace it, before the RVR is opened, with the same loop plus a
# short sleep. Writes are only a few per second, and the RVR's 115200-baud replies fit easily in
# the kernel's buffer between polls.
SDK_POLL_SECONDS = 0.002

def _serial_rw_with_sleep(port):
    while port._SerialObserverPort__running:
        port._SerialObserverPort__write_bytes()
        port._SerialObserverPort__read_bytes()
        time.sleep(SDK_POLL_SECONDS)

if hasattr(SerialObserverPort, '_SerialObserverPort__serial_rw'):
    SerialObserverPort._SerialObserverPort__serial_rw = _serial_rw_with_sleep
else:
    print('WARNING: Sphero SDK layout changed; its serial thread may still busy-wait', flush=True)

rvr = SpheroRvrObserver()

def drive(left, right):
    # Tank drive sets each tread's speed directly. (RC drive, used before, steers toward a heading
    # that it advances by the yaw rate; if the treads slip while turning, the robot lags that
    # heading and keeps turning to catch up after being told to stop or go straight.)
    # Non-blocking: RVR keeps moving while we listen for the next command.
    rvr.drive_tank_si_units(left_velocity=left, right_velocity=right)

def parse(text):
    """Commands in `text`, in the order spoken. A bare "left"/"right" (no "turn") is ignored."""
    words, found = text.split(), []
    for i, w in enumerate(words):
        if w in ('forward', 'backward', 'stop'):
            found.append(w)
        elif w == 'turn' and i + 1 < len(words) and words[i + 1] in ('left', 'right'):
            found.append(f'turn {words[i + 1]}')
    return found

def strict_problems(text, words, lf, lf_ratio, drift, clipped):
    """Why an utterance fails strict mode: (tampering signs, other problems)."""
    tamper, other = [], []
    if clipped:
        tamper.append('clipping')
    if lf > LF_LIMIT:
        tamper.append(f'DC shift {lf:.0f} > {LF_LIMIT}, {lf_ratio:.2f}x the sound > {LF_RATIO}')
    if drift > DRIFT_LIMIT:
        tamper.append(f'DC drift since startup {drift:.0f} > {DRIFT_LIMIT}')
    if text not in COMMANDS:
        other.append('not exactly one command')
    low = [f'{w} {c:.2f}' for w, c in words if c < STRICT_CONF]
    if low:
        other.append(f'low confidence ({", ".join(low)})')
    return tamper, other

def open_jumper():
    try:
        return ModeJumper()
    except Exception as e:                  # not a Pi, lgpio missing, pins busy...
        print(f'WARNING: cannot read the mode jumper ({e}); all modes forced ON', flush=True)
        return None

def new_utterance():
    """Worst raw-signal stats of a mic's current utterance, and the packet where it started."""
    return {'lf': 0.0, 'lf_ratio': 0.0, 'drift': 0.0, 'clipped': False, 'start': None}

if __name__ == '__main__':
    jumper = open_jumper()
    modes = jumper.modes() if jumper else set(MODES)
    print(f'Modes: {describe(modes)}', flush=True)
    checked = time.time()
    print('Waking RVR...', flush=True)
    rvr.wake()
    time.sleep(2)                           # give RVR time to wake up
    rvr.set_custom_control_system_timeout(command_timeout=TIMEOUT_MS)
    current = 'stop'
    n_mics, shown, utt, votes, history = 0, [], [], [], collections.deque(maxlen=HISTORY_PACKETS)
    try:
        # Mic 2 is only recognized in dual-mic mode; otherwise mic 1 alone drives, so it's not needed.
        for n, heard in enumerate(listen(use_mic2=lambda: 'dual-mic' in modes)):   # n counts packets
            if jumper and time.time() - checked >= SWITCH_CHECK_SECONDS:
                checked = time.time()
                if jumper.modes() != modes:
                    modes = jumper.modes()
                    print(f'Modes: {describe(modes)}', flush=True)
            strict, dual = 'strict' in modes, 'dual-mic' in modes
            if len(heard) != n_mics:                    # first packet, or the firmware changed
                n_mics = len(heard)
                shown, utt, votes = [''] * n_mics, [new_utterance() for _ in heard], [None] * n_mics
                history.clear()
            history.append(tuple(h.audio for h in heard))

            # Biased toward stopping: "stop" from any mic acts at once, on Vosk's first guess, while
            # moving waits for final answers. Each mic's events are handled in the order they were
            # spoken: a stop cancels any move before it, and a move said after a stop replaces it.
            stop_now, move = False, None
            for i, h in enumerate(heard):
                label = f'mic {i + 1} ' if n_mics > 1 else ''
                u = utt[i]
                if h.stats['lf_ratio'] > LF_RATIO and h.stats['lf'] > u['lf']:   # only shifts sound can't explain
                    u['lf'], u['lf_ratio'] = h.stats['lf'], h.stats['lf_ratio']
                u['drift'] = max(u['drift'], h.stats['drift'])
                u['clipped'] = u['clipped'] or h.stats['clipped']
                if h.text and u['start'] is None:
                    u['start'] = n
                if h.text and (h.final or h.text != shown[i]):
                    conf = f' {[(w, round(c, 2)) for w, c in h.words]}' if h.final else ''
                    print(f'{label}{">>" if h.final else ".."} [peak {h.stats["peak"]:4.0f}] {h.text!r}{conf}',
                          flush=True)
                shown[i] = '' if h.final else h.text

                events = []                             # ('stop', why) or ('move', command), in order
                if h.rescued == 'before':
                    events.append(('stop', 'rescued'))
                cmds = parse(h.text)
                if 'stop' in cmds and not h.final:
                    events.append(('stop', None))
                if h.final:
                    cmd = cmds[-1] if cmds else None
                    if h.text and strict:
                        tamper, other = strict_problems(h.text, h.words, u['lf'], u['lf_ratio'], u['drift'], u['clipped'])
                        if tamper:
                            print(f'!! {label}strict: possible injected audio ({"; ".join(tamper)}); stopping', flush=True)
                            events.append(('stop', None))
                            cmd = None
                        elif other and cmd != 'stop':
                            print(f'!! {label}strict: ignored ({"; ".join(other)})', flush=True)
                            cmd = None
                    if cmd:
                        events.append(('stop', None) if cmd == 'stop' else ('move', cmd))
                    if cmd and cmd != 'stop' and dual:
                        events[-1] = ('vote', (cmd, n, n if u['start'] is None else u['start']))
                    utt[i] = new_utterance()
                if h.rescued == 'after':
                    events.append(('stop', 'rescued'))

                for kind, what in events:
                    if kind == 'stop':
                        if what == 'rescued':
                            print(f'{label}.. "stop" caught by the stop-only recognizer', flush=True)
                        # Also cancel movement votes still waiting for the other mic, so a command
                        # said before "stop" can't start the robot again once the slower mic agrees.
                        if any(votes):
                            print(f'== stop cancels pending {", ".join(repr(v[0]) for v in votes if v)}', flush=True)
                        stop_now, move, votes = True, None, [None] * n_mics
                    elif kind == 'vote':
                        votes[i] = what
                    elif i == 0:                        # without dual-mic mode, mic 1 drives
                        stop_now, move = False, what

            if dual and n_mics < 2:
                if votes[0]:
                    print(f'!! dual-mic: ignored {votes[0][0]!r}; the Teensy is only sending one mic', flush=True)
                votes = [None] * n_mics
            elif dual:
                if votes[0] and votes[1]:
                    (c0, n0, s0), (c1, n1, s1) = votes
                    if c0 == c1 and abs(n0 - n1) <= AGREE_PACKETS:
                        span = min(n - min(s0, s1) + 2, len(history))   # the utterance, plus one packet before
                        corr = correlation(list(history)[-span:])
                        if corr >= MIN_CORR:
                            print(f'== dual-mic: both mics heard {c0!r} (corr {corr:.2f})', flush=True)
                            stop_now, move = False, c0      # both votes came after any stop (stops clear them)
                        else:
                            print(f'!! dual-mic: ignored {c0!r}; the mics heard different sounds '
                                  f'(corr {corr:.2f} < {MIN_CORR})', flush=True)
                    else:
                        print(f'!! dual-mic: ignored; mic 1 heard {c0!r}, mic 2 heard {c1!r}', flush=True)
                    votes = [None, None]
                for i, v in enumerate(votes):
                    if v and n - v[1] > AGREE_PACKETS:
                        print(f'!! dual-mic: ignored {v[0]!r}; only mic {i + 1} heard it', flush=True)
                        votes[i] = None
            else:
                votes = [None] * n_mics

            target = move or ('stop' if stop_now else current)
            if target != current:
                current = target
                print(f'== now: {current} (treads {COMMANDS[current]} m/s)', flush=True)
                if current == 'stop':
                    rvr.drive_stop()    # the firmware's own stop: brakes both treads to zero
            drive(*COMMANDS[current])   # resent every packet, so one lost packet can't strand the RVR
    except KeyboardInterrupt:
        pass
    finally:
        rvr.drive_stop()
        drive(0, 0)
        rvr.restore_default_control_system_timeout()
        rvr.close()
        ser.close()
        if jumper:
            jumper.close()
