import cv2
import numpy as np


BRIGHTNESS_THRESHOLD = 200
SATURATION_THRESHOLD = 150
TEXTURE_WINDOW = 15


def stage6_rgb_features(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

    H, S, V = cv2.split(hsv)
    Y, Cr, Cb = cv2.split(ycrcb)

    hsv_mask = cv2.inRange(
        hsv,
        np.array([0, 100, 140], dtype=np.uint8),
        np.array([35, 255, 255], dtype=np.uint8),
    )

    ycrcb_mask = (
        (Cr > 150)
        & (Cr.astype(np.int16) > Cb.astype(np.int16) + 20)
        & (Y > 80)
    ).astype(np.uint8) * 255

    baseline = cv2.bitwise_and(hsv_mask, ycrcb_mask)

    brightness = cv2.inRange(
        V,
        BRIGHTNESS_THRESHOLD,
        255,
    )

    saturation = cv2.inRange(
        S,
        SATURATION_THRESHOLD,
        255,
    )

    strict = cv2.bitwise_and(
        baseline,
        cv2.bitwise_and(brightness, saturation),
    )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    sx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    sy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    sobel = cv2.magnitude(sx, sy)

    texture = cv2.blur(
        sobel,
        (TEXTURE_WINDOW, TEXTURE_WINDOW),
    )

    B, G, R = [
        bgr[:, :, j].astype(np.float32)
        for j in range(3)
    ]

    green = (
        (H >= 30)
        & (H <= 95)
        & (S > 36)
        & (V > 32)
        & (G > 0.92 * R)
    )

    brown = (
        (H >= 4)
        & (H <= 28)
        & (S > 38)
        & (S < 195)
        & (V >= 43)
        & (V <= 194)
    )

    return {
        "hsv": hsv,
        "ycrcb": ycrcb,
        "hsv_mask": hsv_mask,
        "ycrcb_mask": ycrcb_mask,
        "baseline": baseline,
        "brightness": brightness,
        "saturation": saturation,
        "strict_bright_sat": strict,
        "sobel": sobel,
        "texture": texture,
        "green": green.astype(np.uint8) * 255,
        "brown_candidate": brown.astype(np.uint8) * 255,
    }
