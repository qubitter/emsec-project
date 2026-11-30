# Voice control for a Sphero RVR+: say "forward", "back", "left", "right" or "stop".
# SDK: https://github.com/sphero-inc/sphero-sdk-raspberrypi-python
import re
import time
from sphero_sdk import SpheroRvrObserver
from recognize import sliding_windows, transcribe, ser, MIC_GAIN

WINDOW_SECONDS = 3      # audio per transcription (max 5); must exceed (hop or transcription time) + longest command
HOP_SECONDS = 0.5       # how often a new window is transcribed; shorter = faster reaction to "stop"
SPEED = 0.3             # m/s
TURN_RATE = 45          # deg/s, positive = counter-clockwise (left)
TIMEOUT_MS = 30000      # RVR stops on its own if it gets no command for this long (default is 2 s)
MAX_NEW_TOKENS = 16     # commands are short; caps time spent on noise/hallucinations
LONGEST_WORD = 1.0      # seconds; used to warn when windows stop overlapping enough

COMMANDS = {            # word: (linear velocity m/s, yaw rate deg/s)
    'stop':      (0, 0),
    'forward':   (SPEED, 0),
    'forwards':  (SPEED, 0),
    'back':      (-SPEED, 0),
    'backward':  (-SPEED, 0),
    'backwards': (-SPEED, 0),
    'left':      (0, TURN_RATE),
    'right':     (0, -TURN_RATE),
}

rvr = SpheroRvrObserver()

def drive(linear, yaw):
    # Non-blocking: RVR keeps moving while we listen for the next command.
    rvr.drive_rc_si_units(linear_velocity=linear, yaw_angular_velocity=yaw, flags=0)

def parse(text):
    # Overlapping windows still hold older words, so the most recent (last) command wins.
    # "Stop" takes effect as soon as it is said, unless another command is said after it.
    words = [w for w in re.findall(r'[a-z]+', text.lower()) if w in COMMANDS]
    return words[-1] if words else None

if __name__ == '__main__':
    rvr.wake()
    time.sleep(2)                           # give RVR time to wake up
    rvr.set_custom_control_system_timeout(command_timeout=TIMEOUT_MS)
    try:
        for audio in sliding_windows(WINDOW_SECONDS, HOP_SECONDS):
            t = time.time()
            text = transcribe(audio, MAX_NEW_TOKENS)
            elapsed = time.time() - t
            if elapsed > WINDOW_SECONDS - LONGEST_WORD:
                print(f'WARNING: transcription took {elapsed:.1f} s; increase WINDOW_SECONDS or words may be missed')
            cmd = parse(text)
            peak = abs(audio).max() * 2048 / MIC_GAIN      # loudest sample in this window, in ADC counts
            print(f'>> [peak {peak:4.0f}] {text!r} -> {cmd}')
            if cmd:
                drive(*COMMANDS[cmd])   # resending the same command is harmless
    except KeyboardInterrupt:
        pass
    finally:
        drive(0, 0)
        rvr.restore_default_control_system_timeout()
        rvr.close()
        ser.close()
