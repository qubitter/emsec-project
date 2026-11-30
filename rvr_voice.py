# Voice control for a Sphero RVR+: say "forward", "backward", "turn left", "turn right" or "stop".
# SDK: https://github.com/sphero-inc/sphero-sdk-raspberrypi-python
import time
from sphero_sdk import SpheroRvrObserver
from recognize import listen, ser

SPEED = 0.3             # m/s
TURN_RATE = 45          # deg/s, positive = counter-clockwise (left)
TIMEOUT_MS = 30000      # RVR stops on its own if it gets no command for this long (default is 2 s)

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

if __name__ == '__main__':
    print('Waking RVR...', flush=True)
    rvr.wake()
    time.sleep(2)                           # give RVR time to wake up
    rvr.set_custom_control_system_timeout(command_timeout=TIMEOUT_MS)
    current, shown = 'stop', ''
    try:
        for text, final, peak in listen():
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
                print(f'{">>" if final else ".."} [peak {peak:4.0f}] {text!r}', flush=True)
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
