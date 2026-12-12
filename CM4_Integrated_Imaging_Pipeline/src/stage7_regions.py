import cv2
import numpy as np


def stage7_regions(features, min_area=5):
    baseline = features["baseline"]

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )

    opened = cv2.morphologyEx(
        baseline,
        cv2.MORPH_OPEN,
        kernel,
    )

    cleaned = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel,
    )

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cleaned,
        connectivity=8,
    )

    keep_ids = [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]

    kept = np.isin(labels, keep_ids).astype(np.uint8) * 255

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        kept,
        connectivity=8,
    )

    H, S, V = cv2.split(features["hsv"])
    Y, Cr, Cb = cv2.split(features["ycrcb"])

    texture = features["texture"]
    strict = features["strict_bright_sat"]

    image_h, image_w = kept.shape
    image_area = image_h * image_w

    regions = []

    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])

        inside = labels[y:y + h, x:x + w] == i

        region_S = S[y:y + h, x:x + w][inside]
        region_V = V[y:y + h, x:x + w][inside]
        region_Cr = Cr[y:y + h, x:x + w][inside]
        region_texture = texture[y:y + h, x:x + w][inside]

        strict_pixels = strict[y:y + h, x:x + w][inside] > 0

        area_fraction = area / image_area
        aspect_ratio = w / max(h, 1)
        extent = area / max(w * h, 1)

        mean_Cr = float(np.mean(region_Cr))
        mean_S = float(np.mean(region_S))
        std_S = float(np.std(region_S))

        p90_V = float(np.percentile(region_V, 90))
        p99_V = float(np.percentile(region_V, 99))

        max_V = int(np.max(region_V))
        std_V = float(np.std(region_V))

        bright_fraction = float(np.mean(region_V >= 215))
        bright_core_fraction = float(np.mean(region_V >= 232))
        bright_sat_fraction = float(np.mean(strict_pixels))

        mean_texture = float(np.mean(region_texture))

        margin = 8

        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(image_w, x + w + margin)
        y1 = min(image_h, y + h + margin)

        neighborhood_V = V[y0:y1, x0:x1]

        background = np.ones(
            neighborhood_V.shape,
            dtype=bool,
        )

        background[
            y - y0:y - y0 + h,
            x - x0:x - x0 + w,
        ] = False

        if np.any(background):
            background_median = float(
                np.median(neighborhood_V[background])
            )
            local_contrast = (
                float(np.mean(region_V))
                - background_median
            )
        else:
            local_contrast = 0.0

        regions.append({
            "id": i,
            "label": i,
            "area": area,
            "bbox": (x, y, w, h),
            "centroid": (
                float(centroids[i, 0]),
                float(centroids[i, 1]),
            ),
            "area_fraction": area_fraction,
            "aspect_ratio": aspect_ratio,
            "extent": extent,
            "mean_Cr": mean_Cr,
            "mean_S": mean_S,
            "std_S": std_S,
            "p90_V": p90_V,
            "p99_V": p99_V,
            "max_V": max_V,
            "std_V": std_V,
            "bright_fraction": bright_fraction,
            "bright_core_fraction": bright_core_fraction,
            "bright_sat_fraction": bright_sat_fraction,
            "mean_texture": mean_texture,
            "local_contrast": float(local_contrast),
        })

    return {
        "opened": opened,
        "cleaned": cleaned,
        "kept": kept,
        "labels": labels,
        "regions": regions,
    }
