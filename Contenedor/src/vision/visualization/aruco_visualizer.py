"""
aruco_visualizer.py

Herramientas de visualización para ArUco.

Responsabilidades:
    - Dibujar marcadores
    - Dibujar ejes de pose
    - Dibujar centros
    - Dibujar métricas
    - Dibujar información de tracking

No realiza:
    - Detección
    - Tracking
    - Control PID
    - Movimiento de servos
"""

from typing import List

import cv2
import numpy as np


class ArucoVisualizer:

    # =====================================================
    # Centro del marcador
    # =====================================================

    @staticmethod
    def draw_marker_centers(
        frame,
        detections
    ):
        """
        Dibuja el centro geométrico
        de cada marcador.
        """

        for detection in detections:

            cv2.circle(
                frame,
                (
                    detection.center_x,
                    detection.center_y
                ),
                5,
                (0, 0, 255),
                -1
            )

        return frame

    # =====================================================
    # Bounding box
    # =====================================================

    @staticmethod
    def draw_bounding_boxes(
        frame,
        detections
    ):
        """
        Dibuja el contorno del marcador.
        """

        for detection in detections:

            corners = (
                detection.corners
                .reshape(4, 2)
                .astype(int)
            )

            for i in range(4):

                pt1 = tuple(corners[i])

                pt2 = tuple(
                    corners[(i + 1) % 4]
                )

                cv2.line(
                    frame,
                    pt1,
                    pt2,
                    (0, 255, 0),
                    2
                )

        return frame

    # =====================================================
    # Texto del marcador
    # =====================================================

    @staticmethod
    def draw_marker_info(
        frame,
        detections
    ):
        """
        Dibuja ID y distancia.
        """

        for detection in detections:

            text_position = (
                detection.center_x + 10,
                detection.center_y - 10
            )

            cv2.putText(
                frame,
                f"ID: {detection.marker_id}",
                text_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"{detection.distance:.2f} m",
                (
                    text_position[0],
                    text_position[1] + 20
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

        return frame

    # =====================================================
    # Ejes de pose 3D
    # =====================================================

    @staticmethod
    def draw_pose_axes(
        frame,
        detections,
        camera_matrix,
        dist_coeffs,
        marker_length
    ):
        """
        Dibuja los ejes XYZ proyectados.
        """

        axis_length = marker_length

        axis_points = np.array(
            [
                [0, 0, 0],
                [axis_length, 0, 0],
                [0, axis_length, 0],
                [0, 0, axis_length]
            ],
            dtype=np.float32
        )

        for detection in detections:

            image_points, _ = cv2.projectPoints(
                axis_points,
                detection.rvec,
                detection.tvec,
                camera_matrix,
                dist_coeffs
            )

            image_points = (
                image_points
                .reshape(-1, 2)
                .astype(int)
            )

            origin = tuple(image_points[0])

            # X = rojo

            cv2.line(
                frame,
                origin,
                tuple(image_points[1]),
                (0, 0, 255),
                3
            )

            # Y = verde

            cv2.line(
                frame,
                origin,
                tuple(image_points[2]),
                (0, 255, 0),
                3
            )

            # Z = azul

            cv2.line(
                frame,
                origin,
                tuple(image_points[3]),
                (255, 0, 0),
                3
            )

        return frame

    # =====================================================
    # Centro de imagen
    # =====================================================

    @staticmethod
    def draw_frame_center(
        frame
    ):
        """
        Dibuja el centro óptico
        de la imagen.
        """

        height, width = frame.shape[:2]

        cx = width // 2
        cy = height // 2

        cv2.line(
            frame,
            (cx - 15, cy),
            (cx + 15, cy),
            (255, 255, 0),
            2
        )

        cv2.line(
            frame,
            (cx, cy - 15),
            (cx, cy + 15),
            (255, 255, 0),
            2
        )

        return frame

    # =====================================================
    # Error del tracker
    # =====================================================

    @staticmethod
    def draw_tracking_info(
        frame,
        tracking_result
    ):
        """
        Dibuja información de tracking.
        """

        if tracking_result.marker_found:

            cv2.putText(
                frame,
                f"Error X: {tracking_result.error_x:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Error Y: {tracking_result.error_y:.1f}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        elif tracking_result.lost:

            cv2.putText(
                frame,
                "TARGET LOST",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "TEMPORARY LOSS",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        return frame

    # =====================================================
    # Pipeline completo de dibujo
    # =====================================================

    @classmethod
    def render(
        cls,
        frame,
        detections,
        tracking_result,
        camera_matrix,
        dist_coeffs,
        marker_length
    ):
        """
        Renderiza una escena completa.
        """

        frame = cls.draw_frame_center(
            frame
        )

        frame = cls.draw_bounding_boxes(
            frame,
            detections
        )

        frame = cls.draw_marker_centers(
            frame,
            detections
        )

        frame = cls.draw_marker_info(
            frame,
            detections
        )

        frame = cls.draw_pose_axes(
            frame,
            detections,
            camera_matrix,
            dist_coeffs,
            marker_length
        )

        frame = cls.draw_tracking_info(
            frame,
            tracking_result
        )

        return frame