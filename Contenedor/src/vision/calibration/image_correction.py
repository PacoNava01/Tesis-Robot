"""
image_correction.py

Aplica corrección geométrica
a imágenes capturadas.
"""

import cv2


def correct_frame(
    frame,
    camera_matrix,
    dist_coeffs
):

    corrected = cv2.undistort(
        frame,
        camera_matrix,
        dist_coeffs,
        None,
        camera_matrix
    )

    return corrected