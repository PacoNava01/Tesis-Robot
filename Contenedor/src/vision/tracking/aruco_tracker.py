"""
aruco_tracker.py

Sistema de seguimiento de marcadores ArUco.

Responsabilidades:
    - Seleccionar marcador objetivo
    - Calcular error respecto al centro de imagen
    - Filtrar ruido mediante suavizado exponencial
    - Gestionar pérdidas temporales de detección

No realiza:
    - Detección ArUco
    - Movimiento de servos
    - Control PID
    - Visualización
"""

from dataclasses import dataclass
from typing import Optional #Optional[T] es simplemente un alias para: El valor puede ser del tipo T o None.
import time


# ==========================================================
# Resultado del seguimiento
# ==========================================================

@dataclass
class TrackingResult:
    """
    Resultado de una iteración de seguimiento.
    """

    marker_found: bool

    marker_id: Optional[int]

    distance: Optional[float]

    center_x: Optional[int]
    center_y: Optional[int]

    error_x: float
    error_y: float

    filtered_error_x: float
    filtered_error_y: float

    lost: bool


# ==========================================================
# Tracker principal
# ==========================================================

class ArucoTracker:
    """
    Seguimiento de un marcador específico.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        target_marker_id: int,
        detection_timeout: float = 0.20,
        filter_alpha: float = 0.20
    ):

        # --------------------------------------
        # Geometría de imagen
        # --------------------------------------

        self.frame_width = frame_width
        self.frame_height = frame_height

        self.center_x = frame_width // 2
        self.center_y = frame_height // 2

        # --------------------------------------
        # Objetivo a seguir
        # --------------------------------------

        self.target_marker_id = target_marker_id

        # --------------------------------------
        # Configuración
        # --------------------------------------

        self.detection_timeout = detection_timeout

        self.filter_alpha = filter_alpha

        # --------------------------------------
        # Estado interno
        # --------------------------------------

        self.last_detection_time = None

        self.last_error_x = 0.0
        self.last_error_y = 0.0

        self.filtered_error_x = 0.0
        self.filtered_error_y = 0.0

    # ======================================================
    # Filtro exponencial
    # ======================================================

    def _low_pass_filter(
        self,
        current_value: float,
        new_value: float
    ) -> float:
        """
        Filtro exponencial simple.

        Reduce vibraciones y ruido del seguimiento.
        """

        return (
            current_value * (1.0 - self.filter_alpha)
            + new_value * self.filter_alpha
        )

    # ======================================================
    # Buscar marcador objetivo
    # ======================================================

    def _get_target(
        self,
        detections
    ):
        """
        Busca el marcador que estamos siguiendo.

        Retorna:
            MarkerPose o None
        """

        for detection in detections:

            if detection.marker_id == self.target_marker_id:

                return detection

        return None

    # ======================================================
    # Proceso principal
    # ======================================================

    def update(
        self,
        detections
    ) -> TrackingResult:
        """
        Actualiza el estado del tracker.

        Parameters
        ----------
        detections : list[MarkerPose]

        Returns
        -------
        TrackingResult
        """

        target = self._get_target(
            detections
        )

        # ==================================================
        # Objetivo encontrado
        # ==================================================

        if target is not None:

            self.last_detection_time = (
                time.monotonic()
            )

            # ----------------------------------------------
            # Error respecto al centro de cámara
            # ----------------------------------------------

            error_x = (
                self.center_x
                - target.center_x
            )

            error_y = (
                self.center_y
                - target.center_y
            )

            self.last_error_x = error_x
            self.last_error_y = error_y

            # ----------------------------------------------
            # Filtrado
            # ----------------------------------------------

            self.filtered_error_x = (
                self._low_pass_filter(
                    self.filtered_error_x,
                    error_x
                )
            )

            self.filtered_error_y = (
                self._low_pass_filter(
                    self.filtered_error_y,
                    error_y
                )
            )

            return TrackingResult(
                marker_found=True,

                marker_id=target.marker_id,

                distance=target.distance,

                center_x=target.center_x,
                center_y=target.center_y,

                error_x=error_x,
                error_y=error_y,

                filtered_error_x=self.filtered_error_x,
                filtered_error_y=self.filtered_error_y,

                lost=False
            )

        # ==================================================
        # Objetivo NO encontrado
        # ==================================================

        lost = True

        if self.last_detection_time is not None:

            dt = (
                time.monotonic()
                - self.last_detection_time
            )

            # ----------------------------------------------
            # Pérdida temporal
            # ----------------------------------------------

            if dt < self.detection_timeout:

                lost = False

        return TrackingResult(
            marker_found=False,

            marker_id=None,

            distance=None,

            center_x=None,
            center_y=None,

            error_x=self.last_error_x,
            error_y=self.last_error_y,

            filtered_error_x=self.filtered_error_x,
            filtered_error_y=self.filtered_error_y,

            lost=lost
        )

    # ======================================================
    # Reinicio manual
    # ======================================================

    def reset(self):
        """
        Reinicia completamente el tracker.
        """

        self.last_detection_time = None

        self.last_error_x = 0.0
        self.last_error_y = 0.0

        self.filtered_error_x = 0.0
        self.filtered_error_y = 0.0