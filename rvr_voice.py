# Voice control for a Sphero RVR+: say "up" or "go" (forward), "down" (back), "left", "right" or "stop".
# SDK: https://github.com/sphero-inc/sphero-sdk-raspberrypi-python
import collections
import time
from sphero_sdk import SpheroRvrObserver
from recognize import sliding_windows, classify, ser, MIC_GAIN

WINDOW_SECONDS = 1      # the keyword model listens to 1 s at a time
HOP_SECONDS = 0.25      # how often a new window is checked; shorter = faster reaction to "stop"
LONGEST_WORD = 0.6      # seconds; a word is always caught if WINDOW - max(HOP, model time) >= this
CONFIRM = 2             # a word counts once it wins this many of the last VOTE windows; windows holding
VOTE = 3                # just part of a word misfire (the tail of "stop" can read as "up"), but only once
SPEED = 0.3             # m/s
TURN_RATE = 45          # deg/s, positive = counter-clockwise (left)
TIMEOUT_MS = 30000      # RVR stops on its own if it gets no command for this long (default is 2 s)

COMMANDS = {            # keyword: (linear velocity m/s, yaw rate deg/s)
    'stop':  (0, 0),
    'up':    (SPEED, 0),        # forward
    'go':    (SPEED, 0),        # forward
    'down':  (-SPEED, 0),       # back
    'left':  (0, TURN_RATE),
    'right': (0, -TURN_RATE),
}

rvr = SpheroRvrObserver()

def drive(linear, yaw):
    # Non-blocking: RVR keeps moving while we listen for the next command.
    rvr.drive_rc_si_units(linear_velocity=linear, yaw_angular_velocity=yaw, flags=0)

if __name__ == '__main__':
    rvr.wake()
    time.sleep(2)                           # give RVR time to wake up
    rvr.set_custom_control_system_timeout(command_timeout=TIMEOUT_MS)
    recent = collections.deque(maxlen=VOTE)     # newest classifications
    current = 'stop'                            # command the RVR is carrying out
    try:
        for audio in sliding_windows(WINDOW_SECONDS, HOP_SECONDS):
            t = time.time()
            word = classify(audio)
            elapsed = time.time() - t
            if elapsed > WINDOW_SECONDS - LONGEST_WORD:
                print(f'WARNING: classification took {elapsed:.2f} s; words may be missed')
            recent.append(word)
            if word in COMMANDS and recent.count(word) >= CONFIRM and word != current:
                current = word
                print(f'== now: {current} {COMMANDS[current]}')
            if word != '_silence_':
                peak = abs(audio).max() * 2048 / MIC_GAIN  # loudest sample in this window, in ADC counts
                print(f'>> [peak {peak:4.0f}] {word}')
            drive(*COMMANDS[current])   # resent every window, so one lost packet can't strand the RVR
    except KeyboardInterrupt:
        pass
    finally:
        drive(0, 0)
        rvr.restore_default_control_system_timeout()
        rvr.close()
        ser.close()
