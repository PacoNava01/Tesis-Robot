"""
vision_test.py

Prueba integral del pipeline de visión.

Módulos evaluados:
    - Cámara
    - Calibración
    - Segmentación HSV
    - Estimación de distancia

Controles:
    q      -> salir
    ENTER  -> salir
"""

from pathlib import Path

import cv2
import numpy as np

from camera import init_camera,corregir_frame
from calibration import (load_calibration,undistort_frame)
from segmentation import (RED,GREEN,BLUE,segment_multiple_colors)
from distance_estimation import (PinholeModel,estimate_distance_pinhole)


# ============================================================================
# Configuración
# ============================================================================

CALIBRATION_FILE = Path("/home/pacon/Tesis-Robot/data/RaspcamHQ_calib.json")

COLORS_TO_DETECT = [RED,GREEN,BLUE]

REAL_MARKER_WIDTH_CM = 15.0


# ============================================================================
# Utilidades
# ============================================================================

COLOR_MAP = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0)
  }


# ============================================================================
# Principal
# ============================================================================

def main():

    print("\n=== Vision Test ===\n")

    # ---------------------------------------------------------------------
    # Calibración
    # ---------------------------------------------------------------------

    try:

        camera_matrix, dist_coeffs = load_calibration(CALIBRATION_FILE)

        print("Calibración cargada")

    except Exception as exc:

        print(f"Error cargando calibración:\n{exc}")
        return

    # ---------------------------------------------------------------------
    # Cámara
    # ---------------------------------------------------------------------

    camera = init_camera()

    if camera is None:
        return

    # ---------------------------------------------------------------------
    # Modelo pinhole
    # ---------------------------------------------------------------------

    focal_length_px = camera_matrix[0, 0]

    pinhole_model = PinholeModel(focal_length_px=focal_length_px,
                                 object_width_m=REAL_MARKER_WIDTH_CM)

    print(f"f_x detectado: "f"{focal_length_px:.2f}px")

    cv2.namedWindow("Vision Test",cv2.WINDOW_AUTOSIZE)

    cv2.namedWindow("Masks",cv2.WINDOW_NORMAL)

    try:
        while True:
            frame = cv2.rotate(camera.capture_array(), cv2.ROTATE_180)
            if frame is None:
                break
            # -------------------------------------------------------------
            # Corrección geométrica
            # -------------------------------------------------------------
            
            frame_corrected = undistort_frame(frame,camera_matrix,dist_coeffs)

            # -------------------------------------------------------------
            # Segmentación
            # -------------------------------------------------------------

            masks, detections = (segment_multiple_colors(frame_corrected,COLORS_TO_DETECT))

            output = frame_corrected.copy()

            # -------------------------------------------------------------
            # Distancias
            # -------------------------------------------------------------

            for detection in detections:

                if detection.bbox_w <= 0:
                    continue

                distance_cm = (estimate_distance_pinhole(detection.bbox_w,pinhole_model))

                draw_color = COLOR_MAP.get(detection.color_name,(255, 255, 255))

                cv2.rectangle(output,(detection.bbox_x,detection.bbox_y,),
                              (detection.bbox_x+ detection.bbox_w,
                               detection.bbox_y+ detection.bbox_h,),draw_color,2)

                cv2.putText(
                  output,(f"{detection.color_name} | "f"{distance_cm:.1f} cm"),
                  (detection.bbox_x,detection.bbox_y - 10,),
                  cv2.FONT_HERSHEY_SIMPLEX,0.6,draw_color,2
                )

            # -------------------------------------------------------------
            # Vista combinada de máscaras
            # -------------------------------------------------------------

            mask_views = []

            for color_name, mask in masks.items():

                mask_bgr = cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
                
                cv2.putText(mask_bgr,color_name,(10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX,1,
                          (255, 255, 255),2)
            mask_views.append(mask_bgr)

            if mask_views:

                masks_panel = cv2.hconcat(mask_views)

                cv2.imshow("Masks",masks_panel)

            # -------------------------------------------------------------
            # Mostrar salida final
            # -------------------------------------------------------------data/RaspcamHQ_calib.json

            cv2.imshow("Vision Test",output)

            key = cv2.waitKey(1) & 0xFF

            if key in (13, ord("q")):
                break

    finally:

        print("\nLiberando recursos...")

        camera.stop()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
