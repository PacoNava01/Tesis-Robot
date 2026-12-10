
import time

from control_robot import Carro


# Configuración de pines
PINES_IZQ = (17, 27, 12)
PINES_DER = (23, 22, 13)
PIN_STBY = 24


def leer_velocidad(mensaje):
    """Solicita una velocidad entre -1.0 y 1.0."""
    while True:
        try:
            velocidad = float(input(mensaje))

            if -1.0 <= velocidad <= 1.0:
                return velocidad

            print("La velocidad debe estar entre -1.0 y 1.0.")

        except ValueError:
            print("Introduce un valor numérico válido.")


def leer_duracion():
    """Solicita la duración de la prueba en segundos."""
    while True:
        try:
            duracion = float(input("Duración de la prueba (s): "))

            if duracion > 0:
                return duracion

            print("La duración debe ser mayor que cero.")

        except ValueError:
            print("Introduce un valor numérico válido.")


def ejecutar_prueba(carro):
    """Ejecuta una prueba con velocidades independientes."""

    print("\n--- Configuración de prueba ---")

    v_l = leer_velocidad("Velocidad izquierda (v_l): ")
    v_r = leer_velocidad("Velocidad derecha (v_r): ")
    duracion = leer_duracion()

    print("\nConfiguración:")
    print(f"  v_l = {v_l:.2f}")
    print(f"  v_r = {v_r:.2f}")
    print(f"  Tiempo = {duracion:.2f} s")

    input("\nPresiona ENTER para iniciar la prueba...")

    try:
        print("\nEjecutando prueba...")

        carro.mover(v_l, v_r)
        time.sleep(duracion)

    finally:
        carro.detener()
        print("Prueba finalizada. Motores detenidos.")


def menu_pruebas():
    """Menú principal de pruebas de movimiento."""

    print("\n================================")
    print("     PRUEBAS DE TRACCIÓN")
    print("================================")
    print("1. Ejecutar nueva prueba")
    print("2. Salir")

    return input("\nSelecciona una opción: ").strip()


def main():

    with Carro(PINES_IZQ, PINES_DER, PIN_STBY) as carro:

        print("\nSistema de pruebas iniciado.")

        try:
            while True:

                opcion = menu_pruebas()

                if opcion == "1":
                    ejecutar_prueba(carro)

                elif opcion == "2":
                    print("\nFinalizando programa.")
                    break

                else:
                    print("\nOpción no válida.")

        except KeyboardInterrupt:
            print("\nInterrupción del usuario.")

        finally:
            carro.detener()
            print("Robot detenido correctamente.")


if __name__ == "__main__":
    main()
