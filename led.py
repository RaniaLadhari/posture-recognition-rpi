"""
led.py - LED on a GPIO pin driven by the posture labels

Role: Pi actuator, called by server_multi.py as led.update(people)
Rule: ON if at least one person is not lying (unknown counts as not lying); OFF if everyone is lying
Inputs : list of people dicts with a label field
Outputs: GPIO pin state (prints LED disabled when no GPIO is available)
Env vars (default): LEDPIN (17), NOPERSON_ON (0; 1 turns the LED on when nobody is visible)
"""
import os
PIN = int(os.environ.get("LEDPIN", 17))
NO_PERSON_ON = os.environ.get("NOPERSON_ON", "0") == "1"
led = None
try:
    from gpiozero import LED
    led = LED(PIN)
except Exception as e:
    print("LED disabled:", e)

def update(people):
    if not people:
        on = NO_PERSON_ON
    else:
        on = any(p["label"] != "lying" for p in people)
    if led is None:
        return
    if on and not led.is_lit:
        led.on()
    elif not on and led.is_lit:
        led.off()
