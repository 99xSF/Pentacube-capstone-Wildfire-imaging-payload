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

# Values frozen from the Colab preprocessing section.
NORMALIZATION_LOW_PERCENTILE = 2
NORMALIZATION_HIGH_PERCENTILE = 98
NORMALIZATION_STRENGTH = 0.25

CLAHE_CLIP_LIMIT = 1.5
CLAHE_GRID_SIZE = (8, 8)
CLAHE_STRENGTH = 0.35


def resize_image(image, max_width=MAX_WIDTH, max_height=MAX_HEIGHT):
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


def denoise_bilateral(image):
    return cv2.bilateralFilter(
        image,
        d=7,
        sigmaColor=60,
        sigmaSpace=7,
    )


def normalize_luminance(image):
    # Normalize luminance only so RGB color information is preserved.
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    low = np.percentile(y, NORMALIZATION_LOW_PERCENTILE)
    high = np.percentile(y, NORMALIZATION_HIGH_PERCENTILE)

    if high - low < 1:
        return image.copy()

    stretched = np.clip(
        (y - low) * 255.0 / (high - low),
        0,
        255,
    )

    normalized_y = (
        (1 - NORMALIZATION_STRENGTH) * y
        + NORMALIZATION_STRENGTH * stretched
    )

    ycrcb[:, :, 0] = np.clip(
        normalized_y,
        0,
        255,
    ).astype(np.uint8)

    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_clahe_luminance(image):
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_GRID_SIZE,
    )
    clahe_y = clahe.apply(y)

    ycrcb[:, :, 0] = cv2.addWeighted(
        y,
        1 - CLAHE_STRENGTH,
        clahe_y,
        CLAHE_STRENGTH,
        0,
    )

    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def preprocess_image(image, quality, force=False):
    image = resize_image(image)

    if not quality["okay_to_process"] and not force:
        return False, {
            "final_decision": "REJECT_QUALITY",
            "color_reference": None,
            "analysis_image": None,
            "denoise_applied": False,
            "quality_override": False,
        }

    color_reference = image.copy()
    working = image.copy()

    denoise_applied = (
        quality["noise_decision"] == "PROCESS_HIGH_NOISE"
    )

    if denoise_applied:
        working = denoise_bilateral(working)

    normalized = normalize_luminance(working)
    analysis_image = apply_clahe_luminance(normalized)

    return True, {
        "final_decision": quality["final_decision"],
        "color_reference": color_reference,
        "analysis_image": analysis_image,
        "denoise_applied": denoise_applied,
        "quality_override": bool(force and not quality["okay_to_process"]),
    }


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save image: {path}")


def preprocess_frame(frame_id, force=False):
    frame_id = str(frame_id).zfill(6)
    frame_dir = DATA_ROOT / f"frame_{frame_id}"

    rgb_file = frame_dir / "raw" / f"rgb_{frame_id}.jpg"
    metadata_file = frame_dir / "metadata" / f"frame_{frame_id}.json"

    for path in (rgb_file, metadata_file):
        if not path.exists():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_file.read_text())

    if "quality" not in metadata:
        raise RuntimeError(
            f"Quality results missing. Run: "
            f"python3 src/quality.py {frame_id}"
        )

    image = cv2.imread(str(rgb_file), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read RGB image: {rgb_file}")

    start = time.perf_counter()
    okay, result = preprocess_image(
        image,
        metadata["quality"]["rgb"],
        force=force,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    output_dir = frame_dir / "preprocessed"
    color_reference_file = None
    analysis_file = None

    if okay:
        output_dir.mkdir(parents=True, exist_ok=True)

        color_reference_file = (
            output_dir / f"rgb_color_reference_{frame_id}.png"
        )
        analysis_file = (
            output_dir / f"rgb_analysis_{frame_id}.png"
        )

        save_image(
            color_reference_file,
            result["color_reference"],
        )
        save_image(
            analysis_file,
            result["analysis_image"],
        )

    preprocessing = {
        "rgb": {
            "status": (
                "PROCESSED_QUALITY_OVERRIDE"
                if result.get("quality_override")
                else ("PROCESSED" if okay else "SKIPPED_REJECTED")
            ),
            "final_decision": result["final_decision"],
            "quality_override": result.get("quality_override", False),
            "denoise_applied": result["denoise_applied"],
            "color_reference_file": (
                str(color_reference_file)
                if color_reference_file is not None
                else None
            ),
            "analysis_file": (
                str(analysis_file)
                if analysis_file is not None
                else None
            ),
            "preprocessing_ms": float(elapsed_ms),
        },
        "routing": {
            "rgb": "CONTINUE" if okay else "REJECT",
        },
        "parameters": {
            "bilateral": {
                "d": 7,
                "sigma_color": 60,
                "sigma_space": 7,
            },
            "normalization": {
                "low_percentile": NORMALIZATION_LOW_PERCENTILE,
                "high_percentile": NORMALIZATION_HIGH_PERCENTILE,
                "strength": NORMALIZATION_STRENGTH,
            },
            "clahe": {
                "clip_limit": CLAHE_CLIP_LIMIT,
                "grid_size": list(CLAHE_GRID_SIZE),
                "strength": CLAHE_STRENGTH,
            },
        },
    }

    metadata["preprocessing"] = preprocessing
    metadata_file.write_text(json.dumps(metadata, indent=4))

    print(f"Frame {frame_id}")
    print(
        f"RGB preprocessing: "
        f"{preprocessing['rgb']['status']} | "
        f"denoise={preprocessing['rgb']['denoise_applied']} | "
        f"{elapsed_ms:.1f} ms"
    )
    print("Route:", preprocessing["routing"]["rgb"])

    return preprocessing


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(
            "Usage: python3 src/preprocessing.py "
            "<frame_number> [--force-quality]"
        )
        sys.exit(1)

    force = len(sys.argv) == 3 and sys.argv[2] == "--force-quality"
    preprocess_frame(sys.argv[1], force=force)
