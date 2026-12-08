"""
control_robot.py

Controlador para robot diferencial basado en gpiozero.

Características:
- Control independiente de motores.
- Compensación polinómica del motor derecho.
- Gestión automática del pin STBY.
- Estimación cinemática de velocidad lineal y angular.
- Interfaz interactiva para pruebas.

Autor: Francisco Nava
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from gpiozero import Motor, OutputDevice, Robot

# ============================================================
# Configuración de logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuración física del robot
# ============================================================


@dataclass
class ConfigRobot:
    ancho_via_cm: float = 20.0

    # Umbral mínimo efectivo de PWM
    pwm_minimo_efectivo: float = 0.4

    # Corrección adicional del motor derecho
    offset_compensacion: float = 0.2

    # Modelo experimental:
    # v [cm/s] = m * PWM(%) + b
    pendiente_velocidad: float = 0.58
    ordenada_velocidad: float = 15.53


# ============================================================
# Clase principal
# ============================================================


class Carro:
    """
    Controlador para un robot diferencial con:

    - Compensación polinómica del motor derecho.
    - Gestión del pin STBY del driver.
    - Estimación cinemática de velocidades reales.
    """

    COEFICIENTES_COMPENSACION = {
        "a": 0.9356779218031275,
        "b": -1.864449111530371,
        "c": 1.1723900277729624,
        "d": -0.2070794160209165,
    }

    def __init__(self,left_pins: tuple[int, int, int],right_pins: tuple[int, int, int],
                 stby_pin: int,invertir_stby: bool = False,config: Optional[ConfigRobot] = None) -> None:
        """
        Parameters
        ----------
        left_pins : (IN1, IN2, PWM)
        right_pins : (IN1, IN2, PWM)
        stby_pin : pin STBY del driver
        invertir_stby : True si STBY es activo en bajo
        """

        self.config = config or ConfigRobot()

        self.stby = OutputDevice(stby_pin,active_high=not invertir_stby)

        self.activar_driver()

        motor_izq = Motor(forward=left_pins[0],backward=left_pins[1],enable=left_pins[2])
        motor_der = Motor(forward=right_pins[0],backward=right_pins[1],enable=right_pins[2])

        self.robot = Robot(left=motor_izq,right=motor_der)

    # ============================================================
    # Context Manager
    # ============================================================

    def __enter__(self) -> "Carro":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.apagar_driver()

    # ============================================================
    # Utilidades
    # ============================================================

    @staticmethod
    def _clamp(valor: float,minimo: float = -1.0,maximo: float = 1.0) -> float:
        """Limita un valor al rango permitido."""
        return max(minimo, min(maximo, valor))

    def _compensacion(self, pwm: float) -> float:
        """
        Calcula el factor de corrección polinómico
        para el motor derecho.
        """

        a, b, c, d = (
            self.COEFICIENTES_COMPENSACION[k]
            for k in ("a", "b", "c", "d")
        )

        x = max(self.config.pwm_minimo_efectivo,min(1.0, pwm))

        error = (a * x**3+ b * x**2+ c * x+ d)

        return 1.0 - error

    def _compensar_derecho(self,velocidad: float) -> float:
        """
        Aplica compensación al motor derecho.
        """

        magnitud = abs(velocidad)

        if magnitud < self.config.pwm_minimo_efectivo:
            return velocidad

        factor = self._compensacion(magnitud)

        return math.copysign(magnitud * factor- self.config.offset_compensacion,velocidad,)

    def _velocidad_derecha_corregida(self,vel_izq: float,vel_der: float) -> float:
        """
        Aplica compensación únicamente cuando ambos
        motores giran en el mismo sentido.
        """

        if vel_izq * vel_der < 0:
            return self._clamp(vel_der)

        return self._clamp(self._compensar_derecho(vel_der))

    # ============================================================
    # Cinemática
    # ============================================================

    def _pwm_a_velocidad_fisica(self,pwm_norm: float) -> float:
        """
        Convierte PWM normalizado [-1,1]
        a velocidad física [cm/s].
        """

        magnitud = abs(pwm_norm)

        if magnitud < self.config.pwm_minimo_efectivo:
            return 0.0

        pwm_porcentaje = magnitud * 100.0

        velocidad = (self.config.pendiente_velocidad* pwm_porcentaje+ self.config.ordenada_velocidad)

        return math.copysign(velocidad,pwm_norm)

    def estimar_velocidades_chasis(self,vel_izq: float,vel_der: float,
                                   ancho_via_cm: Optional[float] = None) -> Tuple[float, float]:
        """
        Estima velocidades reales del vehículo.

        Returns
        -------
        (v, omega)

        v      : velocidad lineal [cm/s]
        omega  : velocidad angular [rad/s]
        """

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

        velocidad_angular = ((v_r - v_l) / ancho)

        return (velocidad_lineal,velocidad_angular)

    # ============================================================
    # Movimiento
    # ============================================================

    def mover(self,vel_izq: float,vel_der: float) -> None:
        """
        Envía velocidades independientes a los motores.
        """

        v_i = self._clamp(vel_izq)
        v_d = self._velocidad_derecha_corregida(
            vel_izq,
            vel_der,
        )

        self.robot.left_motor.value = v_i
        self.robot.right_motor.value = v_d

    def accion(self,tipo: str,velocidad: float = 0.5) -> None:
        """
        Ejecuta acciones predefinidas.
        """

        acciones = {
            "avanzar": (velocidad, velocidad),
            "retroceder": (-velocidad, -velocidad),
            "izquierda": (-velocidad, velocidad),
            "derecha": (velocidad, -velocidad),
        }

        if tipo not in acciones:
            logger.warning("Acción '%s' no reconocida.",tipo)
            return

        vel_izq, vel_der = acciones[tipo]
        self.mover(vel_izq, vel_der)

    def detener(self) -> None:
        """Detiene ambos motores."""
        self.robot.stop()

    # ============================================================
    # Driver
    # ============================================================

    def activar_driver(self) -> None:
        """Habilita el driver."""

        self.stby.on()
        logger.info("Driver habilitado.")

    def apagar_driver(self) -> None:
        """Apaga el driver de forma segura."""

        self.detener()
        self.stby.off()

        logger.info("Driver apagado. Motores detenidos.")


# ============================================================
# Utilidades de interfaz
# ============================================================


def leer_velocidad(mensaje: str) -> float:
    while True:
        try:
            valor = float(input(mensaje))

            if -1.0 <= valor <= 1.0:
                return valor

            print("Valor fuera del rango [-1.0, 1.0].")

        except ValueError:
            print("Introduce un número válido.")


def leer_flotante_positivo(mensaje: str) -> float:
    while True:
        try:
            valor = float(input(mensaje))

            if valor > 0:
                return valor

            print("Introduce un valor positivo.")

        except ValueError:
            print("Entrada no válida.")


def menu_pruebas():
    print("\n========== MENÚ DE GIROS ==========")
    print("1. Giro suave")
    print("2. Giro medio")
    print("3. Giro asimétrico")
    print("4. Rotación (spin)")
    print("===================================")

    opcion = input("Selecciona opción (1-4): ")

    acciones = {
        "1": "suave",
        "2": "medio",
        "3": "asimetrico",
        "4": "rotacion",
    }

    tipo = acciones.get(opcion)

    if tipo is None:
        return None, None, None, None

    vel_izq = leer_velocidad("Velocidad izquierda [-1.0, 1.0]: ")
    vel_der = leer_velocidad("Velocidad derecha [-1.0, 1.0]: ")

    duracion = leer_flotante_positivo("Duración [s]: ")

return (tipo,vel_izq,vel_der,duracion)


def ejecucion_giro(carro: Carro,tipo: str,vel_izq: float,vel_der: float,duracion: float) -> None:
    """
    Ejecuta una prueba de movimiento.
    """

    v, omega = carro.estimar_velocidades_chasis(
        vel_izq,
        vel_der,
    )

    print("\n--------------------------------")
    print(f"Tipo de giro : {tipo}")
    print(f"Motor Izq    : {vel_izq:.2f}")
    print(f"Motor Der    : {vel_der:.2f}")
    print(f"Duración     : {duracion:.2f} s")
    print(f"Vel. lineal  : {v:.2f} cm/s")
    print(f"Vel. angular : {omega:.2f} rad/s")
    print("--------------------------------")

    carro.mover(vel_izq,vel_der)

    time.sleep(duracion)

    carro.detener()


# ============================================================
# Programa principal
# ============================================================

if __name__ == "__main__":

    PINES_IZQ = (17, 27, 12)
    PINES_DER = (23, 22, 13)
    PIN_STBY = 24

    try:
        with Carro(PINES_IZQ,PINES_DER,PIN_STBY,) as carrito:

            while True:

              (tipo,vel_izq,vel_der,duracion,) = menu_pruebas()

                if tipo is None:
                    print("\nOpción inválida. ""Intenta nuevamente.")
                    continue

                ejecucion_giro(carrito,tipo,vel_izq,vel_der,duracion)

                seguir = input("\n¿Realizar otra prueba? (s/n): ")

                if seguir.lower() != "s":
                    break

    except KeyboardInterrupt:
        logger.info("Operación interrumpida por el usuario.")
