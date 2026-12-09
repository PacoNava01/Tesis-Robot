from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

from gpiozero import Motor, OutputDevice, Robot


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# Configuración
# ============================================================

@dataclass
class ConfigRobot:
    ancho_via_cm: float = 20.0

    # Factor calibrado experimentalmente
    factor_giro: float = 0.5
    pwm_minimo_efectivo: float = 0.4
    offset_compensacion: float = 0.2

    # Modelo experimental de velocidad
    pendiente_velocidad: float = 0.58
    ordenada_velocidad: float = 15.53


# ============================================================
# Controlador principal
# ============================================================

class Carro:

    COEFICIENTES_COMPENSACION = (
        0.9356779218031275,
        -1.864449111530371,
        1.1723900277729624,
        -0.2070794160209165,
    )

    def __init__(
        self,
        left_pins: tuple[int, int, int],
        right_pins: tuple[int, int, int],
        stby_pin: int,
        invertir_stby: bool = False,
        config: Optional[ConfigRobot] = None,
    ) -> None:

        self.config = config or ConfigRobot()

        self.stby = OutputDevice(
            stby_pin,
            active_high=not invertir_stby,
        )

        self.activar_driver()

        motor_izq = Motor(
            forward=left_pins[0],
            backward=left_pins[1],
            enable=left_pins[2],
        )

        motor_der = Motor(
            forward=right_pins[0],
            backward=right_pins[1],
            enable=right_pins[2],
        )

        self.robot = Robot(
            left=motor_izq,
            right=motor_der,
        )

    # ========================================================
    # Context Manager
    # ========================================================

    def __enter__(self) -> Carro:
        return self

    def __exit__(
        self,
        exc_type,
        exc_val,
        exc_tb,
    ) -> bool:

        if exc_type:
            logger.error(
                "Excepción no controlada: %s",
                exc_val,
            )

        self.apagar_driver()

        return False

    # ========================================================
    # Utilidades
    # ========================================================

    @staticmethod
    def _clamp(
        valor: float,
        minimo: float = -1.0,
        maximo: float = 1.0,
    ) -> float:

        return max(minimo, min(maximo, valor))

    @staticmethod
    def _es_spin(
        vel_izq: float,
        vel_der: float,
    ) -> bool:

        return vel_izq * vel_der < 0

    @staticmethod
    def _normalizar_ruedas(
        vel_izq: float,
        vel_der: float,
    ) -> tuple[float, float]:

        escala = max(
            abs(vel_izq),
            abs(vel_der),
            1.0,
        )

        return (
            vel_izq / escala,
            vel_der / escala,
        )

    # ========================================================
    # Compensación
    # ========================================================

    def _compensacion(
        self,
        pwm: float,
    ) -> float:

        a, b, c, d = self.COEFICIENTES_COMPENSACION

        x = max(
            self.config.pwm_minimo_efectivo,
            min(1.0, pwm),
        )

        error = ((a * x + b) * x + c) * x + d

        return 1.0 - error

    def _compensar_derecho(
        self,
        velocidad: float,
    ) -> float:

        magnitud = abs(velocidad)

        if magnitud < self.config.pwm_minimo_efectivo:
            return velocidad

        factor = self._compensacion(magnitud)

        corregido = max(
            0.0,
            magnitud * factor - self.config.offset_compensacion,
        )

        return math.copysign(corregido, velocidad)

    def _velocidad_derecha_corregida(
        self,
        vel_izq: float,
        vel_der: float,
    ) -> float:

        if self._es_spin(vel_izq, vel_der):
            return self._clamp(vel_der)

        return self._clamp(
            self._compensar_derecho(vel_der)
        )

    # ========================================================
    # Cinemática y movimiento directo
    # ========================================================

    def mover(
        self,
        vel_izq: float,
        vel_der: float,
    ) -> None:
        """Control directo de los motores mediante PWM normalizado."""

        v_i = self._clamp(vel_izq)

        v_d = self._velocidad_derecha_corregida(
            vel_izq,
            vel_der,
        )

        logger.debug(
            "PWM -> Izq: %.3f Der: %.3f",
            v_i,
            v_d,
        )

        self.robot.left_motor.value = v_i
        self.robot.right_motor.value = v_d

    def conducir(
        self,
        v: float,
        omega: float,
    ) -> None:
        """Control cinemático diferencial."""

        vel_izq = (
            v
            - omega * self.config.factor_giro
        )

        vel_der = (
            v
            + omega * self.config.factor_giro
        )

        vel_izq, vel_der = self._normalizar_ruedas(
            vel_izq,
            vel_der,
        )

        self.mover(
            vel_izq,
            vel_der,
        )

    # ========================================================
    # Estimación de velocidades del chasis
    # ========================================================

    def _pwm_a_velocidad_fisica(
        self,
        pwm_norm: float,
    ) -> float:

        magnitud = abs(pwm_norm)

        if magnitud < self.config.pwm_minimo_efectivo:
            return 0.0

        pwm_porcentaje = magnitud * 100.0

        velocidad = (
            self.config.pendiente_velocidad * pwm_porcentaje
            + self.config.ordenada_velocidad
        )

        return math.copysign(velocidad, pwm_norm)

    def estimar_velocidades_chasis(
        self,
        vel_izq: float,
        vel_der: float,
        ancho_via_cm: Optional[float] = None,
    ) -> tuple[float, float]:

        ancho = (
            ancho_via_cm
            if ancho_via_cm is not None
            else self.config.ancho_via_cm
        )

        v_i_pwm = self._clamp(vel_izq)

        v_d_pwm = self._velocidad_derecha_corregida(vel_izq,vel_der)

        v_l = self._pwm_a_velocidad_fisica(v_i_pwm)
        v_r = self._pwm_a_velocidad_fisica(v_d_pwm)

        velocidad_lineal = (v_l + v_r) / 2.0

        velocidad_angular = (v_r - v_l) / ancho

        return (velocidad_lineal,velocidad_angular)

    # ========================================================
    # API de alto nivel
    # ========================================================

    def avanzar(self,velocidad: float = 0.5) -> None:

        self.conducir(v=velocidad,omega=0.0)

    def retroceder(self,velocidad: float = 0.5) -> None:

        self.conducir(v=-velocidad,omega=0.0)

    def girar_izquierda(self,velocidad: float = 0.6) -> None:

        self.conducir(v=0.0,omega=velocidad)

    def girar_derecha(self,velocidad: float = 0.6) -> None:

        self.conducir(v=0.0,omega=-velocidad)

    def detener(self) -> None:
        self.robot.stop()

    # ========================================================
    # Ejecutores temporales
    # ========================================================

    def ejecutar(
        self,
        vel_izq: float,
        vel_der: float,
        duracion: float,
    ) -> None:

        self.mover(vel_izq, vel_der)
        time.sleep(duracion)
        self.detener()

    def ejecutar_cinematico(
        self,
        v: float,
        omega: float,
        duracion: float,
    ) -> None:

        self.conducir(v, omega)
        time.sleep(duracion)
        self.detener()

    # ========================================================
    # Driver
    # ========================================================

    def activar_driver(self) -> None:

        self.stby.on()
        logger.info("Driver habilitado.")

    def apagar_driver(self) -> None:

        self.detener()
        self.stby.off()

        logger.info("Driver apagado. Motores detenidos.")


# ============================================================
# Ejemplo mínimo
# ============================================================

if __name__ == "__main__":

    PINES_IZQ = (17, 27, 12)
    PINES_DER = (23, 22, 13)
    PIN_STBY = 24

    try:
        with Carro(
            PINES_IZQ,
            PINES_DER,
            PIN_STBY,
        ) as carro:

            carro.avanzar(0.5)
            time.sleep(2)

            carro.girar_izquierda(0.6)
            time.sleep(1)

            carro.detener()

    except KeyboardInterrupt:
        logger.info("Interrumpido por el usuario.")
