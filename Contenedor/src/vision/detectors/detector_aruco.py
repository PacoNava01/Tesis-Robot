"""
detector_aruco.py v1
Detector reutilizable de marcadores ArUco.

Responsabilidades:
    - Detectar marcadores
    - Estimar pose 3D
    - Calcular distancia
    - Calcular centro del marcador

No realiza:
    - Renderizado
    - Visualización
    - Control PID
    - Movimiento de servos
"""

from dataclasses import dataclass

import cv2
import cv2.aruco as aruco
import numpy as np


# ==========================================================
# Estructura de datos de salida
# ==========================================================

@dataclass
class MarkerPose:
    """
    Información completa de un marcador detectado.
    """

    marker_id: int

    center_x: int
    center_y: int

    distance: float

    rvec: np.ndarray
    tvec: np.ndarray

    corners: np.ndarray


# ==========================================================
# Detector principal
# ==========================================================

class ArucoDetector:

    def __init__(
        self,
        camera_matrix,
        dist_coeffs,
        marker_length=0.10,
        dictionary_type=aruco.DICT_6X6_100
    ):
        """
        Parameters
        ----------
        camera_matrix : np.ndarray

        dist_coeffs : np.ndarray

        marker_length : float

            Longitud física real en metros.

        dictionary_type : OpenCV ArUco Dictionary
        """

        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs

        self.marker_length = marker_length

        self.dictionary = aruco.getPredefinedDictionary(
            dictionary_type
        )

        # Compatibilidad OpenCV 4.7+
        if hasattr(aruco, "ArucoDetector"):

            parameters = aruco.DetectorParameters()

            self.detector = aruco.ArucoDetector(
                self.dictionary,
                parameters
            )

            self.new_api = True

        else:

            self.parameters = (
                aruco.DetectorParameters_create()
            )

            self.new_api = False

    # ======================================================
    # Detección básica
    # ======================================================

    def detect_markers(
        self,
        frame
    ):
        """
        Detecta marcadores ArUco.

        Returns
        -------
        corners
        ids
        rejected
        """

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY
        )

        if self.new_api:

            corners, ids, rejected = (
                self.detector.detectMarkers(gray)
            )

        else:

            corners, ids, rejected = (
                aruco.detectMarkers(
                    gray,
                    self.dictionary,
                    parameters=self.parameters
                )
            )

        return corners, ids, rejected

    # ======================================================
    # Pose estimation
    # ======================================================

    def estimate_pose(
        self,
        corners,
        ids
    ):
        """
        Calcula la pose 3D de cada marcador.

        Returns
        -------
        List[MarkerPose]
        """

        detections = []

        if ids is None:

            return detections

        # Modelo geométrico del marcador

        half = self.marker_length / 2.0

        object_points = np.array(
            [
                [-half, half, 0],
                [half, half, 0],
                [half, -half, 0],
                [-half, -half, 0]
            ],
            dtype=np.float32
        )

        for marker_corners, marker_id in zip(
            corners,
            ids.flatten()
        ):

            image_points = (
                marker_corners[0]
                .astype(np.float32)
            )

            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if not success:
                continue

            # ==========================================
            # Distancia euclidiana
            # ==========================================

            distance = float(
                np.linalg.norm(tvec)
            )

            # ==========================================
            # Centro del marcador
            # ==========================================

            points = marker_corners.reshape(
                4,
                2
            )

            center_x = int(
                np.mean(points[:, 0])
            )

            center_y = int(
                np.mean(points[:, 1])
            )

            detections.append(

                MarkerPose(
                    marker_id=int(marker_id),

                    center_x=center_x,
                    center_y=center_y,

                    distance=distance,

                    rvec=rvec,
                    tvec=tvec,

                    corners=marker_corners
                )
            )

        return detections

    # ======================================================
    # Pipeline completo
    # ======================================================

    def detect(
        self,
        frame
    ):
        """
        Método principal.

        Parameters
        ----------
        frame : np.ndarray

        Returns
        -------
        list[MarkerPose]
        """

        corners, ids, _ = (
            self.detect_markers(frame)
        )

        detections = (
            self.estimate_pose(
                corners,
                ids
            )
        )

        return detections