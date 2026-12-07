"""
segmentation.py

Segmentación multicolor basada en espacios HSV.

Responsabilidades:
    - Conversión RGB -> HSV
    - Generación de máscaras por color
    - Limpieza morfológica
    - Extracción de regiones candidatas

No incluye:
    - Machine Learning
    - Tracking
    - Estimación de distancia
    - Visualización avanzada
"""

from dataclasses import dataclass

import cv2
import numpy as np


# ============================================================================
# Configuración
# ============================================================================


@dataclass(frozen=True)
class HSVColorConfig:
    """
    Configuración de un color segmentable.

    Algunos colores (ej. rojo) requieren múltiples
    intervalos HSV.
    """

    name: str

    ranges: list[tuple[tuple[int, int, int],tuple[int, int, int]]]

    min_area: float = 400.0


@dataclass(frozen=True)
class SegmentationConfig:

    kernel_size: tuple[int, int] = (5, 5)
    open_iterations: int = 2
    close_iterations: int = 2


# ============================================================================
# Colores predefinidos
# ============================================================================


RED = HSVColorConfig(name="red",ranges=[((0, 100, 100),
                                         (10, 255, 255)),((170, 100, 100),
                                                          (180, 255, 255))])


GREEN = HSVColorConfig(name="green",ranges=[((35, 80, 80),(85, 255, 255))])


BLUE = HSVColorConfig(name="blue",ranges=[((100, 100, 80), (130, 255, 255))])


YELLOW = HSVColorConfig(name="yellow",ranges=[((20, 100, 100), (35, 255, 255))])


ORANGE = HSVColorConfig(name="orange",ranges=[((10, 100, 100), (20, 255, 255))])


# ============================================================================
# Estructuras de datos
# ============================================================================


@dataclass
class Detection:

    color_name: str

    contour: np.ndarray

    area: float

    bbox_x: int
    bbox_y: int

    bbox_w: int
    bbox_h: int

    center_x: int
    center_y: int


# ============================================================================
# Máscaras HSV
# ============================================================================


def create_color_mask(hsv_frame: np.ndarray,color_config: HSVColorConfig) -> np.ndarray:
    """
    Genera una máscara binaria para un color.
    """

    mask = np.zeros(hsv_frame.shape[:2],dtype=np.uint8)

    for lower, upper in color_config.ranges:

        partial_mask = cv2.inRange(hsv_frame,np.array(lower, dtype=np.uint8),np.array(upper, dtype=np.uint8))

        mask = cv2.bitwise_or(mask,partial_mask)

    return mask


# ============================================================================
# Operaciones morfológicas
# ============================================================================


def clean_mask(mask: np.ndarray,config: SegmentationConfig) -> np.ndarray:

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,config.kernel_size)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel,iterations=config.open_iterations)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=config.close_iterations)
    mask = cv2.GaussianBlur(mask,(5, 5),0)

    return mask


# ============================================================================
# Extracción de regiones
# ============================================================================


def extract_detections(mask: np.ndarray,color_name: str,min_area: float) -> list[Detection]:

    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    detections: list[Detection] = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        detections.append(
            Detection(
                color_name=color_name,
                contour=contour,
                area=area,
                bbox_x=x,
                bbox_y=y,
                bbox_w=w,
                bbox_h=h,
                center_x=x + w // 2,
                center_y=y + h // 2
            )
        )

    return detections


# ============================================================================
# Segmentación individual
# ============================================================================


def segment_color(frame_rgb: np.ndarray,color_config: HSVColorConfig,segmentation_config: SegmentationConfig | None = None) -> tuple[np.ndarray, list[Detection]]:

    if segmentation_config is None:
        segmentation_config = SegmentationConfig()

    hsv = cv2.cvtColor(frame_rgb,cv2.COLOR_RGB2HSV)

    mask = create_color_mask(hsv,color_config)

    mask = clean_mask(mask,segmentation_config)

    detections = extract_detections(mask,color_config.name,color_config.min_area)

    return mask, detections


# ============================================================================
# Segmentación multicolor
# ============================================================================


def segment_multiple_colors(frame_rgb: np.ndarray,colors: list[HSVColorConfig],segmentation_config: SegmentationConfig | None = None) -> tuple[dict[str, np.ndarray], list[Detection]]:

    masks: dict[str, np.ndarray] = {}
    detections: list[Detection] = []

    for color in colors:
        mask, color_detections = segment_color(frame_rgb,color,segmentation_config)

        masks[color.name] = mask

        detections.extend(color_detections)

    return masks, detections


# ============================================================================
# Visualización básica
# ============================================================================


def draw_detections(frame_rgb: np.ndarray,detections: list[Detection]) -> np.ndarray:

    output = frame_rgb.copy()

    color_dict = {
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
        "yellow": (255, 255, 0),
        "orange": (255, 165, 0)
    }

    for detection in detections:

        draw_color = color_dict.get(detection.color_name,(255, 255, 255))

        cv2.rectangle(output,
            (detection.bbox_x,
             detection.bbox_y,),
                      (detection.bbox_x + detection.bbox_w,
                       detection.bbox_y + detection.bbox_h,),draw_color,2)

        cv2.putText(output,f"{detection.color_name}",
                    (detection.bbox_x,detection.bbox_y - 10,),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,draw_color,1,cv2.LINE_AA)
    return output
