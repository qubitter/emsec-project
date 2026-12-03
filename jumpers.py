# Hardware switches: each is a jumper shorting two header pins.
#
#   strict mode    pins 38 (GPIO20) - 40 (GPIO21)
#   dual-mic mode  pins 35 (GPIO19) - 37 (GPIO26)
#
# For each pair, DRIVE is open-drain, so it only ever pulls low or floats and never drives high,
# and SENSE is an input with pull-up. Jumpered, SENSE follows DRIVE; open, SENSE stays high. Both
# levels are checked, so a SENSE pin that is stuck low (e.g. jumpered to a GND pin by mistake) reads
# as "not jumpered", and because DRIVE never drives high, a jumper on the wrong pin can't short an
# output.
#
# Uses lgpio, which works on the Pi 5 (RPi.GPIO does not).
import time

JUMPERS = {                 # name: (DRIVE, SENSE) BCM numbers
    'strict':   (20, 21),   # header pins 38, 40
    'dual-mic': (19, 26),   # header pins 35, 37
}
SETTLE = 0.002              # s for the pull-up to settle after each change

class Jumper:
    def __init__(self, name):
        """Raises if the GPIO can't be used (not a Pi, lgpio missing, pins busy)."""
        import lgpio
        self.lg = lgpio
        self.name = name
        self.drive, self.sense = JUMPERS[name]
        self.h = self._open_header_chip()
        lgpio.gpio_claim_output(self.h, self.drive, 1, lgpio.SET_OPEN_DRAIN)   # 1 = released (floating)
        lgpio.gpio_claim_input(self.h, self.sense, lgpio.SET_PULL_UP)

    def _open_header_chip(self):
        # The 40-pin header is gpiochip0 on most kernels, gpiochip4 on older Pi 5 kernels.
        for chip in range(6):
            try:
                h = self.lg.gpiochip_open(chip)
            except self.lg.error:
                continue
            _, lines, _, label = self.lg.gpio_get_chip_info(h)
            if label.startswith('pinctrl-') and lines > max(self.drive, self.sense):   # pinctrl-rp1 (Pi 5), pinctrl-bcm27xx
                return h
            self.lg.gpiochip_close(h)
        raise RuntimeError('no GPIO chip for the 40-pin header found')

    def jumpered(self):
        """True only if SENSE follows DRIVE both low and high (takes ~10 ms)."""
        lg = self.lg
        try:
            for level in (0, 1, 0, 1):
                lg.gpio_write(self.h, self.drive, level)
                time.sleep(SETTLE)
                if lg.gpio_read(self.h, self.sense) != level:
                    return False
            return True
        finally:
            lg.gpio_write(self.h, self.drive, 1)          # leave it released

    def close(self):
        self.lg.gpio_free(self.h, self.drive)
        self.lg.gpio_free(self.h, self.sense)
        self.lg.gpiochip_close(self.h)

if __name__ == '__main__':
    js = [Jumper(n) for n in JUMPERS]
    try:
        while True:
            print('  '.join(f'{j.name}: {"jumpered (ON)" if j.jumpered() else "open (OFF)"}' for j in js))
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for j in js:
            j.close()
