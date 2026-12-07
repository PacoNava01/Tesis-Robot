"""
calibration.py

Módulo de calibración geométrica para cámaras.

Responsabilidades:
    - Cargar parámetros intrínsecos desde JSON.
    - Corregir distorsión radial y tangencial.
    - Proporcionar acceso a parámetros ópticos.

No incluye:
    - Captura de imágenes
    - Segmentación
    - Estimación de distancia
    - Visualización
"""

from pathlib import Path
import json

import cv2
import numpy as np


# ============================================================================
# Carga de calibración
# ============================================================================


def load_calibration(calibration_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Carga los parámetros intrínsecos desde un archivo JSON.

    Parameters
    ----------
    calibration_file : Path

    Returns
    -------
    camera_matrix : np.ndarray

    dist_coeffs : np.ndarray
    """

    if not calibration_file.exists():
        raise FileNotFoundError(f"No existe el archivo de calibración:\n"f"{calibration_file}")

    with open(calibration_file, "r") as file:
        data = json.load(file)

    camera_matrix = np.array(data["camera_matrix"],dtype=np.float32)
    dist_coeffs = np.array(data["distortion_coefficients"],dtype=np.float32).flatten()

    return camera_matrix, dist_coeffs


# ============================================================================
# Corrección de distorsión
# ============================================================================


def undistort_frame(frame: np.ndarray,camera_matrix: np.ndarray,dist_coeffs: np.ndarray) -> np.ndarray:
    """
    Corrige la distorsión geométrica de un frame.

    Parameters
    ----------
    frame
        Imagen original.

    camera_matrix
        Matriz intrínseca K.

    dist_coeffs
        Coeficientes de distorsión.

    Returns
    -------
    np.ndarray
        Imagen corregida.
    """

    return cv2.undistort(frame,camera_matrix,dist_coeffs,None,camera_matrix)


# ============================================================================
# Utilidades ópticas
# ============================================================================


def get_focal_length_x(camera_matrix: np.ndarray) -> float:
    """
    Extrae f_x de la matriz intrínseca.
    """

    return float(camera_matrix[0, 0])


def get_focal_length_y(camera_matrix: np.ndarray) -> float:
    """
    Extrae f_y de la matriz intrínseca.
    """

    return float(camera_matrix[1, 1])


def get_optical_center(camera_matrix: np.ndarray) -> tuple[float, float]:
    """
    Devuelve el centro óptico (c_x, c_y).
    """

    return (float(camera_matrix[0, 2]),float(camera_matrix[1, 2]))


# ============================================================================
# ROI optimizado
# ============================================================================


def compute_optimal_camera_matrix(camera_matrix: np.ndarray,dist_coeffs: np.ndarray,image_size: tuple[int, int],alpha: float = 1.0,):
    """
    Calcula una nueva matriz optimizada para minimizar
    bordes negros tras la corrección.

    Parameters
    ----------
    alpha

    0.0 -> recorte máximo

    1.0 -> conserva todo el campo visual
    """

    return cv2.getOptimalNewCameraMatrix(camera_matrix,dist_coeffs,image_size,alpha,image_size)


def undistort_frame_optimized(frame: np.ndarray,camera_matrix: np.ndarray,dist_coeffs: np.ndarray,alpha: float = 0.0) -> np.ndarray:
    """
    Corrección optimizada usando una nueva
    matriz de cámara calculada.
    """

    height, width = frame.shape[:2]

    new_camera_matrix, roi = (compute_optimal_camera_matrix(camera_matrix,dist_coeffs,(width, height),alpha))

    corrected = cv2.undistort(frame,camera_matrix,dist_coeffs,None,new_camera_matrix)

    x, y, w, h = roi

    if w > 0 and h > 0:
        corrected = corrected[y:y + h,x:x + w,]

    return corrected


# ============================================================================
# Información de calibración
# ============================================================================


def calibration_info(camera_matrix: np.ndarray,dist_coeffs: np.ndarray) -> dict:
    """
    Devuelve un resumen de los parámetros
    intrínsecos.
    """

    return {
        "fx": float(camera_matrix[0, 0]),
        "fy": float(camera_matrix[1, 1]),
        "cx": float(camera_matrix[0, 2]),
        "cy": float(camera_matrix[1, 2]),
        "distortion": dist_coeffs.tolist(),
    }


# ============================================================================
# Test local
# ============================================================================

if __name__ == "__main__":

    CALIBRATION_FILE = Path(
        "/home/pacon/Tesis-Robot/src/Vision/data_calib/"
        "raspberry_pi_hq_calibration.json"
    )

    try:

        camera_matrix, dist_coeffs = (load_calibration(CALIBRATION_FILE))

        info = calibration_info(camera_matrix,dist_coeffs)

        print("\n=== Calibration Info ===\n")

        for key, value in info.items():
            print(f"{key}: {value}")

    except Exception as e:
        print(f"Error cargando calibración:\n{e}")
