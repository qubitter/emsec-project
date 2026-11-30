# Hardware switch for strict mode: a jumper between header pins 38 (GPIO20) and 40 (GPIO21).
#
#   pin 38 (GPIO20) = DRIVE: open-drain, so it only ever pulls low or floats, never drives high
#   pin 40 (GPIO21) = SENSE: input with pull-up
#
# Jumpered, SENSE follows DRIVE; open, SENSE stays high. Both levels are checked, so a SENSE pin that
# is stuck low (e.g. jumpered to the GND on pin 39 by mistake) reads as "not jumpered", and because
# DRIVE never drives high, a jumper on the wrong pin can't short an output.
#
# Uses lgpio, which works on the Pi 5 (RPi.GPIO does not).
import time

DRIVE, SENSE = 20, 21       # BCM numbers (header pins 38 and 40)
SETTLE = 0.002              # s for the pull-up to settle after each change

class StrictSwitch:
    def __init__(self):
        """Raises if the GPIO can't be used (not a Pi, lgpio missing, pins busy)."""
        import lgpio
        self.lg = lgpio
        self.h = self._open_header_chip()
        lgpio.gpio_claim_output(self.h, DRIVE, 1, lgpio.SET_OPEN_DRAIN)   # 1 = released (floating)
        lgpio.gpio_claim_input(self.h, SENSE, lgpio.SET_PULL_UP)

    def _open_header_chip(self):
        # The 40-pin header is gpiochip0 on most kernels, gpiochip4 on older Pi 5 kernels.
        for chip in range(6):
            try:
                h = self.lg.gpiochip_open(chip)
            except self.lg.error:
                continue
            _, lines, _, label = self.lg.gpio_get_chip_info(h)
            if label.startswith('pinctrl-') and lines > SENSE:   # pinctrl-rp1 (Pi 5), pinctrl-bcm27xx
                return h
            self.lg.gpiochip_close(h)
        raise RuntimeError('no GPIO chip for the 40-pin header found')

    def jumpered(self):
        """True only if SENSE follows DRIVE both low and high (takes ~10 ms)."""
        lg = self.lg
        try:
            for level in (0, 1, 0, 1):
                lg.gpio_write(self.h, DRIVE, level)
                time.sleep(SETTLE)
                if lg.gpio_read(self.h, SENSE) != level:
                    return False
            return True
        finally:
            lg.gpio_write(self.h, DRIVE, 1)                # leave it released

    def close(self):
        self.lg.gpio_free(self.h, DRIVE)
        self.lg.gpio_free(self.h, SENSE)
        self.lg.gpiochip_close(self.h)

if __name__ == '__main__':
    s = StrictSwitch()
    try:
        while True:
            print('jumpered (strict)' if s.jumpered() else 'open (normal)')
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        s.close()
