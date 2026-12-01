"""
camera_config.py

Configuración global de cámara.

Todas las aplicaciones del proyecto deben
obtener los parámetros desde este archivo.
"""

# Resolución base de trabajo

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

FRAME_SIZE = (
    FRAME_WIDTH,
    FRAME_HEIGHT
)

# Formato recomendado para Picamera2

FRAME_FORMAT = "RGB888"

# Rotación física de la cámara

ROTATE_180 = True

# Número de cámara

CAMERA_INDEX = 0