import cv2
from pathlib import Path
from ultralytics import YOLO
import time
from src.Vision import Apply_cam_calib, Camara

intervalo = 5
# =====================================================
# RUTAS
# =====================================================

RUTAS = {
    "Json_calib": Path(
        "/home/pacon/Tesis-Robot/src/Vision/data_calib/raspberry_pi_hq_calibration.json"
    ),
    "model_path": Path(
        "/home/pacon/Tesis-Robot/models/customYolo8n.pt"
    ),
}


# =====================================================
# CARGAR MODELO
# =====================================================

model = YOLO(str(RUTAS["model_path"]))

print("Modelo cargado correctamente")
print(model.names)


# =====================================================
# CARGAR CALIBRACIÓN
# =====================================================

try:
    mtx, dist = Apply_cam_calib.cargar_calibracion(
        RUTAS["Json_calib"]
    )

    print("Calibración cargada con éxito")

except Exception as e:

    print(
        f"Aviso de calibración: {e}. "
        f"Se continuará sin calibración."
    )

    mtx = None
    dist = None


# =====================================================
# TEST VISUAL
# =====================================================

def test(visualizacion=True):
    ultima_captura = time.time()

    camera = Camara.init_cam()

    if camera is None:
        print("No se pudo abrir la cámara")
        return

    try:

        while True:

            frame_raw = camera.capture_array()

            if frame_raw is None:
                print("Error: frame vacío")
                break

            # Rotación física de la cámara
            frame_rotated = cv2.rotate(frame_raw,cv2.ROTATE_180)

            # Corregir distorsión
            if mtx is not None and dist is not None:

                frame = cv2.undistort(frame_rotated,mtx,
                                      dist,None,mtx)

            else:

                frame = frame_rotated

            # ====================================
            # INFERENCIA YOLO
            # ====================================

            results = model(frame,conf=0.5,verbose=False)

            # ====================================
            # MOSTRAR DETECCIONES
            # ====================================

            annotated_frame = results[0].plot()

            # ====================================
            # INFORMACIÓN DETECCIONES
            # ====================================

            for box in results[0].boxes:

                x1, y1, x2, y2 = (box.xyxy[0].cpu().numpy())

                conf = float(box.conf[0])

                cls = int(box.cls[0])

                class_name = model.names[cls]

                print(
                    f"{class_name}"
                    f" | Confianza: {conf:.2f}"
                    f" | ({int(x1)}, {int(y1)})"
                    f" -> ({int(x2)}, {int(y2)})"
                )

            # ====================================
            # VISUALIZACIÓN
            # ====================================

            if visualizacion:

                cv2.imshow("YOLOv8 - Conos",annotated_frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
            if not visualizacion:
                tiempo_actual = time.time()

                if tiempo_actual - ultima_captura >= intervalo:
                    nombre = (f"/home/pacon/Tesis-Robot/test/"f"frame_{int(tiempo_actual)}.jpg")

                    cv2.imwrite(nombre,annotated_frame)
                    print(f"Guardado: {nombre}")

                    ultima_captura = tiempo_actual

    finally:

        print("Liberando recursos...")

        camera.stop()

        cv2.destroyAllWindows()


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    test(False)