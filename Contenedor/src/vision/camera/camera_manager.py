"""
camera_manager.py

Administrador de cámara para todo el proyecto.

Responsabilidades:
    - Inicializar Picamera2
    - Capturar frames
    - Liberar recursos

Consumidores:
    - ArUco
    - YOLO
    - Flask
    - Dataset Generator
"""

import cv2

from picamera2 import Picamera2

from .camera_config import (
    FRAME_SIZE,
    FRAME_FORMAT,
    ROTATE_180
)


class CameraManager:

    def __init__(self):

        self.camera = None

    def start(self) -> bool:

        try:

            self.camera = Picamera2()

            config = self.camera.create_video_configuration(
                main={
                    "size": FRAME_SIZE,
                    "format": FRAME_FORMAT
                }
            )

            self.camera.configure(config)

            self.camera.start()

            print("[OK] Cámara inicializada")

            return True

        except Exception as error:

            print(
                f"[ERROR] No se pudo iniciar la cámara: {error}"
            )

            return False

    def get_frame(self):

        if self.camera is None:
            return None

        frame = self.camera.capture_array()

        if frame is None:
            return None

        if ROTATE_180:

            frame = cv2.rotate(
                frame,
                cv2.ROTATE_180
            )

        return frame

    def stop(self):

        try:

            if self.camera is not None:

                self.camera.stop()

                print("[OK] Cámara detenida")

        except Exception as error:

            print(
                f"[ERROR] Liberando cámara: {error}"
            )