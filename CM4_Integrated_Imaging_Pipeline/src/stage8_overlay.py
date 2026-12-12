import cv2
import numpy as np


def make_stage8_overlay(
    bgr,
    strong_mask,
    uncertain_mask,
    alpha=0.60,
):
    overlay = bgr.astype(np.float32).copy()

    strong_pixels = strong_mask > 0
    uncertain_pixels = uncertain_mask > 0

    overlay[uncertain_pixels] = (
        (1 - alpha) * overlay[uncertain_pixels]
        + alpha * np.array(
            [0, 165, 255],
            dtype=np.float32,
        )
    )

    overlay[strong_pixels] = (
        (1 - alpha) * overlay[strong_pixels]
        + alpha * np.array(
            [0, 255, 0],
            dtype=np.float32,
        )
    )

    return np.clip(
        overlay,
        0,
        255,
    ).astype(np.uint8)
