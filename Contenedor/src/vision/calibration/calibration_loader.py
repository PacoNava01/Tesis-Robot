"""
calibration_loader.py

Carga parámetros intrínsecos
de calibración de cámara.
"""

from pathlib import Path

import json

import numpy as np


def load_calibration(
    calibration_path: Path
):

    if not calibration_path.exists():

        raise FileNotFoundError(
            f"No existe: {calibration_path}"
        )

    with open(
        calibration_path,
        "r"
    ) as file:

        data = json.load(file)

    camera_matrix = np.array(
        data["camera_matrix"],
        dtype=np.float32
    )

    dist_coeffs = np.array(
        data["distortion_coefficients"],
        dtype=np.float32
    ).flatten()

    return (
        camera_matrix,
        dist_coeffs
    )