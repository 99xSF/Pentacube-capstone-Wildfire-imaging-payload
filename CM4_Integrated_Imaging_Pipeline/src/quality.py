import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

MAX_WIDTH = 1280
MAX_HEIGHT = 960

# Blur thresholds frozen from the Colab development calibration.
EDGE_GRADIENT_THRESHOLD = 20.0
LOW_TEXTURE_THRESHOLD = 0.11823893229166667
TEXTURED_REJECT_THRESHOLD = 0.30
TEXTURED_PROCESS_THRESHOLD = 0.5450067243476981
LOW_TEXTURE_REJECT_THRESHOLD = 0.29093107919035743
EPS = 1e-6

# Exposure thresholds from the Colab quality gate.
DARK_CLIP_LEVEL = 5
BRIGHT_CLIP_LEVEL = 250
UNDEREXPOSED_MEDIAN_THRESHOLD = 40
UNDEREXPOSED_P95_THRESHOLD = 80
LOW_EXPOSURE_MEDIAN_THRESHOLD = 60
OVEREXPOSED_CLIP_THRESHOLD = 0.35
HIGH_EXPOSURE_CLIP_THRESHOLD = 0.05
OVEREXPOSED_MEDIAN_THRESHOLD = 245

# Noise thresholds from the Colab quality gate.
FLAT_GRADIENT_THRESHOLD = 15
HIGH_NOISE_THRESHOLD = 4.8
REJECT_NOISE_THRESHOLD = 14.6


def resize_image(image, max_width=MAX_WIDTH, max_height=MAX_HEIGHT):
    """Resize while preserving aspect ratio. No upscaling."""
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)

    if scale == 1.0:
        return image.copy()

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    return cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA,
    )


def calculate_blur_score(image):
    """Laplacian variance for a BGR or grayscale image."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(laplacian.var())


def calculate_tiled_sharpness(image, rows=4, cols=4):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    y_edges = np.linspace(0, h, rows + 1, dtype=int)
    x_edges = np.linspace(0, w, cols + 1, dtype=int)
    tile_scores = np.zeros((rows, cols), dtype=np.float64)

    for r in range(rows):
        for c in range(cols):
            tile = gray[
                y_edges[r]:y_edges[r + 1],
                x_edges[c]:x_edges[c + 1],
            ]
            laplacian = cv2.Laplacian(tile, cv2.CV_64F, ksize=3)
            tile_scores[r, c] = laplacian.var()

    summary = {
        "Global": calculate_blur_score(image),
        "Tile Median": float(np.median(tile_scores)),
        "Tile P75": float(np.percentile(tile_scores, 75)),
        "Tile Maximum": float(np.max(tile_scores)),
    }

    return tile_scores, summary


def calculate_edge_blur_features(image):
    image = resize_image(image)

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray_f = gray.astype(np.float32)

    global_laplacian = calculate_blur_score(image)
    _, tile_summary = calculate_tiled_sharpness(image, rows=4, cols=4)

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(gx**2 + gy**2)

    edge_mask = gradient_mag >= EDGE_GRADIENT_THRESHOLD
    edge_density = float(edge_mask.mean())

    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    lap_abs = np.abs(lap)

    if np.any(edge_mask):
        mean_laplacian_edge = float(lap_abs[edge_mask].mean())
        mean_gradient_edge = float(gradient_mag[edge_mask].mean())
        edge_acutance = mean_laplacian_edge / (mean_gradient_edge + EPS)
    else:
        edge_acutance = 0.0

    return {
        "Global Laplacian": float(global_laplacian),
        "Tile P75": float(tile_summary["Tile P75"]),
        "Edge Density": edge_density,
        "Edge Acutance": float(edge_acutance),
    }


def blur_quality_gate(image):
    features = calculate_edge_blur_features(image)
    edge_density = float(features["Edge Density"])
    edge_acutance = float(features["Edge Acutance"])

    # Low-texture scenes are handled separately so smoke/sky are not
    # rejected just because they contain few visible edges.
    if edge_density <= LOW_TEXTURE_THRESHOLD:
        if edge_acutance < LOW_TEXTURE_REJECT_THRESHOLD:
            decision = "REJECT_BLUR"
            okay_to_process = False
        else:
            decision = "PROCESS_LOW_TEXTURE"
            okay_to_process = True
    else:
        if edge_acutance < TEXTURED_REJECT_THRESHOLD:
            decision = "REJECT_BLUR"
            okay_to_process = False
        elif edge_acutance < TEXTURED_PROCESS_THRESHOLD:
            decision = "PROCESS_LOW_CONFIDENCE"
            okay_to_process = True
        else:
            decision = "PROCESS"
            okay_to_process = True

    result = {
        "decision": decision,
        "okay_to_process": okay_to_process,
        "edge_density": edge_density,
        "edge_acutance": edge_acutance,
        "global_laplacian": float(features["Global Laplacian"]),
        "tile_p75": float(features["Tile P75"]),
        "low_texture_threshold": LOW_TEXTURE_THRESHOLD,
        "textured_reject_threshold": TEXTURED_REJECT_THRESHOLD,
        "textured_process_threshold": TEXTURED_PROCESS_THRESHOLD,
        "low_texture_reject_threshold": LOW_TEXTURE_REJECT_THRESHOLD,
    }

    return okay_to_process, result


def calculate_exposure_features(image):
    image = resize_image(image)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    mean_luminance = np.mean(y)
    median_luminance = np.median(y)

    p01 = np.percentile(y, 1)
    p05 = np.percentile(y, 5)
    p95 = np.percentile(y, 95)
    p99 = np.percentile(y, 99)

    dark_clip_fraction = np.mean(y <= DARK_CLIP_LEVEL)
    bright_clip_fraction = np.mean(y >= BRIGHT_CLIP_LEVEL)
    usable_dynamic_range = p99 - p01

    return {
        "Mean Luminance": float(mean_luminance),
        "Median Luminance": float(median_luminance),
        "P01": float(p01),
        "P05": float(p05),
        "P95": float(p95),
        "P99": float(p99),
        "Dark Clip Fraction": float(dark_clip_fraction),
        "Bright Clip Fraction": float(bright_clip_fraction),
        "Usable Dynamic Range": float(usable_dynamic_range),
    }


def exposure_quality_gate(image):
    features = calculate_exposure_features(image)

    median = features["Median Luminance"]
    p95 = features["P95"]
    bright_clip = features["Bright Clip Fraction"]

    if (
        median < UNDEREXPOSED_MEDIAN_THRESHOLD
        and p95 < UNDEREXPOSED_P95_THRESHOLD
    ):
        decision = "REJECT_EXPOSURE"
        reason = "UNDEREXPOSED"
        okay_to_process = False
    elif (
        bright_clip >= OVEREXPOSED_CLIP_THRESHOLD
        or median >= OVEREXPOSED_MEDIAN_THRESHOLD
    ):
        decision = "REJECT_EXPOSURE"
        reason = "OVEREXPOSED"
        okay_to_process = False
    elif median < LOW_EXPOSURE_MEDIAN_THRESHOLD:
        decision = "PROCESS_LOW_EXPOSURE"
        reason = "LOW_EXPOSURE"
        okay_to_process = True
    elif bright_clip >= HIGH_EXPOSURE_CLIP_THRESHOLD:
        decision = "PROCESS_HIGH_EXPOSURE"
        reason = "HIGH_EXPOSURE"
        okay_to_process = True
    else:
        decision = "PROCESS"
        reason = "NORMAL"
        okay_to_process = True

    result = {
        "decision": decision,
        "reason": reason,
        "okay_to_process": okay_to_process,
        "median_luminance": float(median),
        "p05": float(features["P05"]),
        "p95": float(p95),
        "dark_clip_fraction": float(features["Dark Clip Fraction"]),
        "bright_clip_fraction": float(bright_clip),
    }

    return okay_to_process, result


def calculate_noise_features(image):
    image = resize_image(image)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    smooth = cv2.GaussianBlur(y, (5, 5), 0)
    residual = y - smooth

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx**2 + gy**2)

    flat_mask = gradient < FLAT_GRADIENT_THRESHOLD
    flat_fraction = np.mean(flat_mask)
    flat_residual = residual[flat_mask]

    if len(flat_residual) < 100:
        flat_residual = residual.ravel()

    residual_median = np.median(flat_residual)
    mad = np.median(np.abs(flat_residual - residual_median))

    noise_sigma = 1.4826 * mad
    residual_mean_abs = np.mean(np.abs(flat_residual))

    return {
        "Noise Sigma": float(noise_sigma),
        "Residual Mean Abs": float(residual_mean_abs),
        "Flat Region Fraction": float(flat_fraction),
    }


def noise_quality_gate(image):
    features = calculate_noise_features(image)
    noise_sigma = features["Noise Sigma"]

    if noise_sigma >= REJECT_NOISE_THRESHOLD:
        decision = "REJECT_NOISE"
        okay_to_process = False
    elif noise_sigma >= HIGH_NOISE_THRESHOLD:
        decision = "PROCESS_HIGH_NOISE"
        okay_to_process = True
    else:
        decision = "PROCESS"
        okay_to_process = True

    result = {
        "decision": decision,
        "okay_to_process": okay_to_process,
        "noise_sigma": float(noise_sigma),
        "residual_mean_abs": float(features["Residual Mean Abs"]),
        "flat_region_fraction": float(features["Flat Region Fraction"]),
    }

    return okay_to_process, result


def integrated_quality_gate(image):
    blur_okay, blur_result = blur_quality_gate(image)
    exposure_okay, exposure_result = exposure_quality_gate(image)
    noise_okay, noise_result = noise_quality_gate(image)

    quality_flags = []

    if blur_result["decision"] == "PROCESS_LOW_CONFIDENCE":
        quality_flags.append("BLUR_LOW_CONFIDENCE")
    elif blur_result["decision"] == "PROCESS_LOW_TEXTURE":
        quality_flags.append("LOW_TEXTURE")
    elif blur_result["decision"] == "REJECT_BLUR":
        quality_flags.append("BLUR_REJECT")

    if exposure_result["decision"] == "PROCESS_LOW_EXPOSURE":
        quality_flags.append("LOW_EXPOSURE")
    elif exposure_result["decision"] == "PROCESS_HIGH_EXPOSURE":
        quality_flags.append("HIGH_EXPOSURE")
    elif exposure_result["decision"] == "REJECT_EXPOSURE":
        quality_flags.append(f"EXPOSURE_REJECT_{exposure_result['reason']}")

    if noise_result["decision"] == "PROCESS_HIGH_NOISE":
        quality_flags.append("HIGH_NOISE")
    elif noise_result["decision"] == "REJECT_NOISE":
        quality_flags.append("NOISE_REJECT")

    if not blur_okay or not exposure_okay or not noise_okay:
        final_decision = "REJECT_QUALITY"
        okay_to_process = False
    elif quality_flags:
        final_decision = "PROCESS_LOW_CONFIDENCE"
        okay_to_process = True
    else:
        final_decision = "PROCESS"
        okay_to_process = True

    result = {
        "final_decision": final_decision,
        "okay_to_process": okay_to_process,
        "quality_flags": quality_flags,
        "blur_decision": blur_result["decision"],
        "exposure_decision": exposure_result["decision"],
        "noise_decision": noise_result["decision"],
        "blur": blur_result,
        "exposure": exposure_result,
        "noise": noise_result,
    }

    return okay_to_process, result


def evaluate_image_file(image_path):
    image_path = Path(image_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    start = time.perf_counter()
    okay_to_process, result = integrated_quality_gate(image)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    working = resize_image(image)

    result["route"] = "CONTINUE" if okay_to_process else "REJECT"
    result["working_resolution"] = {
        "width": int(working.shape[1]),
        "height": int(working.shape[0]),
    }
    result["quality_processing_ms"] = float(elapsed_ms)
    result["source_image"] = str(image_path)

    return result


def evaluate_frame(frame_id):
    frame_id = str(frame_id).zfill(6)
    frame_dir = DATA_ROOT / f"frame_{frame_id}"

    rgb_file = frame_dir / "raw" / f"rgb_{frame_id}.jpg"
    metadata_file = frame_dir / "metadata" / f"frame_{frame_id}.json"

    for path in (rgb_file, metadata_file):
        if not path.exists():
            raise FileNotFoundError(path)

    rgb = evaluate_image_file(rgb_file)

    quality = {
        "rgb": rgb,
        "routing": {
            "rgb": rgb["route"],
        },
    }

    metadata = json.loads(metadata_file.read_text())
    metadata["quality"] = quality
    metadata_file.write_text(json.dumps(metadata, indent=4))

    print(f"Frame {frame_id}")
    print(
        f"RGB: {rgb['final_decision']} | "
        f"blur={rgb['blur_decision']} | "
        f"exposure={rgb['exposure_decision']} | "
        f"noise={rgb['noise_decision']} | "
        f"{rgb['quality_processing_ms']:.1f} ms"
    )
    print("Route:", rgb["route"])

    return quality


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 src/quality.py <frame_number>")
        sys.exit(1)

    evaluate_frame(sys.argv[1])
