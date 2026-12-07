"""
Captura automática de imágenes para calibración.

Funcionalidades:
    - Captura automática cada N segundos.
    - Corrección geométrica usando parámetros intrínsecos.
    - Visualización en tiempo real.
    - Almacenamiento automático de imágenes corregidas.

Controles:
    Enter -> Salir
    Q     -> Salir
"""

from pathlib import Path
import json
import time

import cv2
import numpy as np
from picamera2 import Picamera2


# =============================================================================
# Configuración
# =============================================================================

INTERVALO_SEGUNDOS = 2.5

RESOLUCION = (640, 480)

RUTA_DESTINO = Path("/home/pacon/Tesis-Robot/src/Vision/data_calib/Red_color_photos")

JSON_CALIBRACION = Path("/home/pacon/Tesis-Robot/src/Vision/data_calib/raspberry_pi_hq_calibration.json")


# =============================================================================
# Cámara
# =============================================================================

def init_camera() -> Picamera2 | None:
    """
    Inicializa la Picamera2 y la deja lista para captura.
    """
    try:
        camera = Picamera2()

        config = camera.create_video_configuration(
            main={"size": RESOLUCION,
                "format": "RGB888"})

        camera.configure(config)
        camera.start()

        print("✅ Cámara inicializada correctamente.")

        return camera

    except Exception as e:
        print(f" Error al inicializar la cámara: {e}")
        return None


# =============================================================================
# Calibración
# =============================================================================

def cargar_calibracion(json_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Carga la matriz intrínseca y los coeficientes
    de distorsión desde un archivo JSON.
    """

    if not json_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo:\n{json_path}")

    with open(json_path, "r") as file:
        data = json.load(file)

    camera_matrix = np.array(data["camera_matrix"],dtype=np.float32)

    dist_coeffs = np.array(data["distortion_coefficients"],dtype=np.float32).flatten()

    return camera_matrix, dist_coeffs


# =============================================================================
# Procesamiento
# =============================================================================

def corregir_frame(frame: np.ndarray,camera_matrix: np.ndarray,dist_coeffs: np.ndarray) -> np.ndarray:
    """
    Aplica corrección geométrica pinhole.
    """

    frame_rotado = cv2.rotate(frame,cv2.ROTATE_180)

    frame_corregido = cv2.undistort(frame_rotado,camera_matrix,dist_coeffs,None,camera_matrix)

    return frame__corregido


# ============================================================================
# Guardado
# =============================================================================

def guardar_imagen(frame: np.ndarray,contador: int) -> int:
    """
    Guarda una imagen y devuelve el siguiente índice.
    """

    nombre_archivo = (RUTA_DESTINO / f"calib_{contador:04d}.jpg")

    cv2.imwrite(str(nombre_archivo),cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    print(f"Imagen guardada: {nombre_archivo}")

    return contador + 1


# =============================================================================
# Principal
# =============================================================================

def main():

    RUTA_DESTINO.mkdir(parents=True,exist_ok=True)

    try:
        camera_matrix, dist_coeffs = cargar_calibracion(JSON_CALIBRACION)

        print(" Calibración cargada correctamente.")

    except Exception as e:
        print(f"error: {e}")
        return

    camera = init_camera()

    if camera is None:
        return

    window_name = "Captura Automatica Corregida"

    cv2.namedWindow(window_name,cv2.WINDOW_AUTOSIZE)

    contador = len(list(RUTA_DESTINO.glob("calib_*.jpg")))

    ultima_captura = time.time()

    print(f"Iniciando capturas "f"cada {INTERVALO_SEGUNDOS} segundos...")

    try:

        while True:

            frame_raw = camera.capture_array()

            if frame_raw is None:
                print("❌ No se pudo capturar el frame.")
                break

            frame_corregido = corregir_frame(frame_raw,camera_matrix,dist_coeffs)

            tiempo_actual = time.time()

            tiempo_transcurrido = (tiempo_actual - ultima_captura)

            tiempo_restante = max(0,round(INTERVALO_SEGUNDOS- tiempo_transcurrido))

            frame_display = frame_corregido.copy()

            cv2.putText(frame_display,
                (f"Siguiente foto en: "f"{tiempo_restante}s | "f"Enter/Q: Salir"),(15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,
                (0, 255, 0),2,cv2.LINE_AA)

            if tiempo_transcurrido >= INTERVALO_SEGUNDOS:

                contador = guardar_imagen(frame_corregido,contador)

                ultima_captura = time.time()

            cv2.imshow(window_name,cv2.cvtColor(frame_display,cv2.COLOR_RGB2BGR))

            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (13, ord("q")):
                break

    finally:

        print("Liberando recursos...")

        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
