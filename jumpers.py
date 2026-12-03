# Hardware mode switch: one female-female jumper cable from header pin 40 to one of these pins.
#
#   cable from pin 40 to   modes
#   (no cable)             none
#   pin 38                 strict
#   pin 36                 dual-mic
#   pin 37                 strict + dual-mic
#
# Pin 40 (GPIO21) is DRIVE: open-drain, so it only ever pulls low or floats and never drives high.
# The other pins are SENSE inputs with pull-ups. A SENSE pin counts as connected only if it follows
# DRIVE both low and high, so a SENSE pin stuck low (e.g. touching a GND pin) doesn't count, and
# because DRIVE never drives high, a cable on the wrong pin can't short an output. If several SENSE
# pins somehow follow, their modes are combined.
#
# Uses lgpio, which works on the Pi 5 (RPi.GPIO does not).
import time

MODES = ('strict', 'dual-mic')
DRIVE = 21                  # BCM number of header pin 40
SENSES = {                  # BCM number: (header pin, modes turned on)
    20: (38, {'strict'}),
    16: (36, {'dual-mic'}),
    26: (37, {'strict', 'dual-mic'}),
}
SETTLE = 0.002              # s for the pull-ups to settle after each change

class ModeJumper:
    def __init__(self):
        """Raises if the GPIO can't be used (not a Pi, lgpio missing, pins busy)."""
        import lgpio
        self.lg = lgpio
        self.h = self._open_header_chip()
        lgpio.gpio_claim_output(self.h, DRIVE, 1, lgpio.SET_OPEN_DRAIN)   # 1 = released (floating)
        for s in SENSES:
            lgpio.gpio_claim_input(self.h, s, lgpio.SET_PULL_UP)

    def _open_header_chip(self):
        # The 40-pin header is gpiochip0 on most kernels, gpiochip4 on older Pi 5 kernels.
        for chip in range(6):
            try:
                h = self.lg.gpiochip_open(chip)
            except self.lg.error:
                continue
            _, lines, _, label = self.lg.gpio_get_chip_info(h)
            if label.startswith('pinctrl-') and lines > max(DRIVE, *SENSES):   # pinctrl-rp1 (Pi 5), pinctrl-bcm27xx
                return h
            self.lg.gpiochip_close(h)
        raise RuntimeError('no GPIO chip for the 40-pin header found')

    def modes(self):
        """The set of modes the cable selects (takes ~10 ms)."""
        lg = self.lg
        follows = set(SENSES)
        try:
            for level in (0, 1, 0, 1):
                lg.gpio_write(self.h, DRIVE, level)
                time.sleep(SETTLE)
                follows = {s for s in follows if lg.gpio_read(self.h, s) == level}
        finally:
            lg.gpio_write(self.h, DRIVE, 1)               # leave it released
        return set().union(*(SENSES[s][1] for s in follows))

    def close(self):
        for g in (DRIVE, *SENSES):
            self.lg.gpio_free(self.h, g)
        self.lg.gpiochip_close(self.h)

def describe(modes):
    return ', '.join(f'{m} {"ON" if m in modes else "OFF"}' for m in MODES)

if __name__ == '__main__':
    j = ModeJumper()
    try:
        while True:
            print(describe(j.modes()))
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        j.close()
