"""Status LEDs on a Raspberry Pi (red: seizure-like activity, green: none).

Wiring (BCM numbering): green LED on GPIO 23, red LED on GPIO 24, each
through a current-limiting resistor to ground. Without RPi.GPIO installed
(any other computer) the LEDs are silently skipped.
"""


class Leds:
    """Status LEDs on a Raspberry Pi; does nothing elsewhere."""

    GREEN, RED = 23, 24

    def __init__(self):
        try:
            import RPi.GPIO as GPIO
        except ImportError:
            self.gpio = None
            return
        self.gpio = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        for pin in (self.GREEN, self.RED):
            GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

    def show(self, seizure):
        if self.gpio:
            self.gpio.output(self.RED, seizure)
            self.gpio.output(self.GREEN, not seizure)

    def close(self):
        """Switch both LEDs off and release the pins (safe to call twice)."""
        if self.gpio:
            for pin in (self.GREEN, self.RED):
                self.gpio.output(pin, self.gpio.LOW)
            self.gpio.cleanup((self.GREEN, self.RED))
            self.gpio = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
