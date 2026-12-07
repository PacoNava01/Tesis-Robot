"""
distance_estimation.py

Módulo para estimación de distancia de marcadores visuales.

Modelos soportados:

1. Modelo experimental basado en área:
   D = sqrt(k / (area - b))

2. Modelo pinhole basado en ancho aparente:
   D = (f_x * W_real) / width_px

Autor:
    Francisco Nava

Proyecto:
    Tesis - Robot Móvil Autónomo
"""

from dataclasses import dataclass
import math

import numpy as np


# =============================================================================
# Configuración de modelos
# =============================================================================


@dataclass(frozen=True)
class AreaModel:
    """
    Parámetros del modelo experimental basado en área.
    """

    k: float
    b: float


@dataclass(frozen=True)
class PinholeModel:
    """
    Parámetros del modelo geométrico pinhole.
    """

    focal_length_px: float
    object_width_m: float


# =============================================================================
# Estimación basada en área
# =============================================================================


def estimate_distance_area(area_px: float,model: AreaModel) -> float:
    """
    Estima la distancia usando el área segmentada.

    Fórmula:

        D = sqrt(k / (area - b))

    Parameters
    ----------
    area_px
        Área detectada en píxeles.

    model
        Modelo calibrado experimentalmente.

    Returns
    -------
    float
        Distancia estimada.
    """

    if area_px <= 0:
        return float("nan")

    denominator = area_px - model.b

    if denominator <= 0:
        return float("nan")

    return float(math.sqrt(model.k / denominator))

# =============================================================================
# Estimación basada en pinhole
# =============================================================================

def estimate_distance_pinhole(width_px: float,model: PinholeModel) -> float:
    """
    Estima la distancia usando el ancho
    observado en la imagen.

    Fórmula:

        D = (f_x * W_real) / width_px
    """

    if width_px <= 0:
        return float("nan")

    return (model.focal_length_px* model.object_width_m/ width_px)


# =============================================================================
# Utilidades
# =============================================================================


def is_valid_distance(distance: float) -> bool:
    """
    Verifica si una distancia es válida.
    """
    return (not np.isnan(distance)and not np.isinf(distance)and distance > 0)


def distance_to_centimeters(distance_m: float) -> float:
    """
    Convierte metros a centímetros.
    """
    return distance_m * 100.0


def distance_to_millimeters(distance_m: float) -> float:
    """
    Convierte metros a milímetros.
    """
    return distance_m * 1000.0


# =============================================================================
# Ejemplo de uso
# =============================================================================

if __name__ == "__main__":

    # -------------------------------------------------------------------------
    # Modelo experimental por área
    # -------------------------------------------------------------------------

    area_model = AreaModel(k=145000.0,b=30.0)

    area_detectada = 2500

    d_area = estimate_distance_area(area_detectada,area_model)

    print(f"Distancia (Área): "f"{d_area:.3f} m")

    # -------------------------------------------------------------------------
    # Modelo pinhole
    # -------------------------------------------------------------------------

    pinhole_model = PinholeModel(focal_length_px=612.0,object_width_m=0.05)

    width_detectado = 115

    d_pinhole = estimate_distance_pinhole(width_detectado,pinhole_model)

    print(f"Distancia (Pinhole): "f"{d_pinhole:.3f} m")
