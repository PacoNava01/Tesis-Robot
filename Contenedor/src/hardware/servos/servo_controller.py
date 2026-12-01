"""
Controlador PCA9685.
"""

from adafruit_servokit import ServoKit


class ServoController:

    def __init__(self):
        self.kit = None

    def initialize(self):
        pass

    def move(
        self,
        servo_id,
        angle
    ):
        pass