# Voice control for a Sphero RVR+: say "forward", "backward", "turn left", "turn right" or "stop".
# SDK: https://github.com/sphero-inc/sphero-sdk-raspberrypi-python
#
# Strict mode (jumper between header pins 38 and 40, see strict_switch.py) hardens recognition
# against injected audio, such as a laser modulated with speech aimed at the MEMS mic. A moving
# command is then only obeyed if the utterance is exactly one command, Vosk is sure of every word,
# and the raw signal shows no sign of tampering (clipping, or a shift in the mic's DC level, which a
# laser's steady light component causes but sound cannot). "stop" is always obeyed.
import time
from sphero_sdk import SpheroRvrObserver
from recognize import listen, ser
from strict_switch import StrictSwitch

SPEED = 0.3             # m/s
TURN_RATE = 45          # deg/s, positive = counter-clockwise (left)
TIMEOUT_MS = 30000      # RVR stops on its own if it gets no command for this long (default is 2 s)
SWITCH_CHECK_SECONDS = 1    # how often the strict-mode jumper is checked
STRICT_CONF = 0.95      # strict: minimum Vosk confidence for every word (real commands score ~1.0)
LF_LIMIT = 15           # strict: max DC-level shift, ADC counts; calibrate from "max lf" in [status]
DRIFT_LIMIT = 30        # strict: max slow DC drift since startup, ADC counts

COMMANDS = {            # phrase: (linear velocity m/s, yaw rate deg/s)
    'stop':       (0, 0),
    'forward':    (SPEED, 0),
    'backward':   (-SPEED, 0),
    'turn left':  (0, TURN_RATE),
    'turn right': (0, -TURN_RATE),
}

rvr = SpheroRvrObserver()

def drive(linear, yaw):
    # Non-blocking: RVR keeps moving while we listen for the next command.
    rvr.drive_rc_si_units(linear_velocity=linear, yaw_angular_velocity=yaw, flags=0)

def parse(text):
    """Commands in `text`, in the order spoken. A bare "left"/"right" (no "turn") is ignored."""
    words, found = text.split(), []
    for i, w in enumerate(words):
        if w in ('forward', 'backward', 'stop'):
            found.append(w)
        elif w == 'turn' and i + 1 < len(words) and words[i + 1] in ('left', 'right'):
            found.append(f'turn {words[i + 1]}')
    return found

def strict_problems(text, words, lf, drift, clipped):
    """Why an utterance fails strict mode: (tampering signs, other problems)."""
    tamper, other = [], []
    if clipped:
        tamper.append('clipping')
    if lf > LF_LIMIT:
        tamper.append(f'DC shift {lf:.0f} > {LF_LIMIT}')
    if drift > DRIFT_LIMIT:
        tamper.append(f'DC drift since startup {drift:.0f} > {DRIFT_LIMIT}')
    if text not in COMMANDS:
        other.append('not exactly one command')
    low = [f'{w} {c:.2f}' for w, c in words if c < STRICT_CONF]
    if low:
        other.append(f'low confidence ({", ".join(low)})')
    return tamper, other

def open_switch():
    try:
        return StrictSwitch()
    except Exception as e:                  # not a Pi, lgpio missing, pins busy...
        print(f'WARNING: cannot read the strict-mode jumper ({e}); strict mode forced ON', flush=True)
        return None

if __name__ == '__main__':
    switch = open_switch()
    strict = switch is None or switch.jumpered()
    print(f'Strict mode {"ON" if strict else "OFF"}', flush=True)
    checked = time.time()
    print('Waking RVR...', flush=True)
    rvr.wake()
    time.sleep(2)                           # give RVR time to wake up
    rvr.set_custom_control_system_timeout(command_timeout=TIMEOUT_MS)
    current, shown = 'stop', ''
    utt_lf, utt_drift, utt_clipped = 0.0, 0.0, False    # worst raw-signal stats in this utterance
    try:
        for text, final, words, stats in listen():
            if switch and time.time() - checked >= SWITCH_CHECK_SECONDS:
                checked = time.time()
                if switch.jumpered() != strict:
                    strict = not strict
                    print(f'Strict mode {"ON" if strict else "OFF"}', flush=True)
            utt_lf, utt_drift = max(utt_lf, stats['lf']), max(utt_drift, stats['drift'])
            utt_clipped = utt_clipped or stats['clipped']
            cmds = parse(text)
            # Biased toward stopping: "stop" acts on Vosk's first guess, mid-utterance, while moving
            # waits for its final answer. Within one utterance the last command spoken wins.
            if 'stop' in cmds and not final:
                target = 'stop'
            elif final and cmds:
                target = cmds[-1]
            else:
                target = current
            if text and (final or text != shown):
                conf = f' {[(w, round(c, 2)) for w, c in words]}' if final else ''
                print(f'{">>" if final else ".."} [peak {stats["peak"]:4.0f}] {text!r}{conf}', flush=True)
            if final and strict and text:
                tamper, other = strict_problems(text, words, utt_lf, utt_drift, utt_clipped)
                if tamper:
                    print(f'!! strict: possible injected audio ({"; ".join(tamper)}); stopping', flush=True)
                    target = 'stop'
                elif other and target != 'stop':
                    print(f'!! strict: ignored ({"; ".join(other)})', flush=True)
                    target = current
            if final:
                utt_lf, utt_drift, utt_clipped = 0.0, 0.0, False
            shown = '' if final else text
            if target != current:
                current = target
                print(f'== now: {current} {COMMANDS[current]}', flush=True)
            drive(*COMMANDS[current])   # resent every packet, so one lost packet can't strand the RVR
    except KeyboardInterrupt:
        pass
    finally:
        drive(0, 0)
        rvr.restore_default_control_system_timeout()
        rvr.close()
        ser.close()
        if switch:
            switch.close()
