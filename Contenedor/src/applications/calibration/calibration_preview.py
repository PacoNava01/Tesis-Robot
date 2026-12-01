"""
Vista previa de calibración.

Objetivo:

1. Abrir cámara
2. Corregir distorsión
3. Mostrar resultado
"""

from pathlib import Path

import cv2

from src.vision.camera.camera_manager import (
    CameraManager
)

from src.vision.calibration.calibration_loader import (
    load_calibration
)

from src.vision.calibration.image_correction import (
    correct_frame
)


CALIBRATION_FILE = Path(
    "src/vision/calibration/raspberry_pi_hq_calibration.json"
)


def main():

    mtx, dist = load_calibration(
        CALIBRATION_FILE
    )

    camera = CameraManager()

    if not camera.start():

        return

    try:

        while True:

            frame = camera.get_frame()

            if frame is None:
                continue

            corrected = correct_frame(
                frame,
                mtx,
                dist
            )

            preview = cv2.cvtColor(
                corrected,
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(
                "Calibration Preview",
                preview
            )

            key = cv2.waitKey(1)

            if key == ord("q"):

                break

    finally:

        camera.stop()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()