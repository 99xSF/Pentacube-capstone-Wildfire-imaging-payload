import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from acquisition import RGBCameraAcquisition, get_next_frame_number
from preprocessing import preprocess_frame
from quality import evaluate_frame
from stage5_obscuration import (
    DEFAULT_ALTITUDE_M,
    make_stage5_view,
    stage5_obscuration,
)
from stage6_rgb import stage6_rgb_features
from stage7_regions import stage7_regions
from stage8_fusion import stage8_fusion
from stage8_overlay import make_stage8_overlay

import acquisition
import preprocessing
import quality


# This copy runs from its own folder (for example CM4_Integrated_Imaging_Pipeline), so frames,
# results and logs are saved there, not in the previous development directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

# The acquisition, quality and preprocessing files are unchanged copies.
# Point them at this folder too, so nothing is saved in the previous development directory.
for module in (acquisition, preprocessing, quality):
    module.PROJECT_ROOT = PROJECT_ROOT
    module.DATA_ROOT = DATA_ROOT

# Stage 5: remove fire candidates on tiles that are heavily obscured
# (thick smoke or cloud) before Stage 7. Set to False to compare without it.
APPLY_STAGE5_MASK = True


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save image: {path}")


def json_safe_region(region):
    saved = {}

    for key, value in region.items():
        if key == "rule_checks":
            saved[key] = {
                name: bool(passed)
                for name, passed in value.items()
            }
        elif isinstance(value, tuple):
            saved[key] = list(value)
        elif isinstance(value, np.generic):
            saved[key] = value.item()
        else:
            saved[key] = value

    return saved


def run_stage5_to_8(frame_id, preprocessing, altitude_m=DEFAULT_ALTITUDE_M):
    rgb_preprocessing = preprocessing["rgb"]

    if rgb_preprocessing["status"] not in ( "PROCESSED","PROCESSED_QUALITY_OVERRIDE"):
        return None

    image_file = Path(
        rgb_preprocessing["color_reference_file"]
    )

    bgr = cv2.imread(
        str(image_file),
        cv2.IMREAD_COLOR,
    )

    if bgr is None:
        raise RuntimeError(
            f"Could not read image: {image_file}"
        )

    frame_dir = DATA_ROOT / f"frame_{frame_id}"
    output_dir = frame_dir / "dsp"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stage 5 uses the color reference image (not the enhanced analysis image).
    start = time.perf_counter()
    obscuration = stage5_obscuration(bgr, altitude_m)
    stage5_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    features = stage6_rgb_features(bgr)
    stage6_ms = (time.perf_counter() - start) * 1000.0

    if APPLY_STAGE5_MASK and obscuration is not None:
        for key in ("baseline", "strict_bright_sat"):
            features[key] = cv2.bitwise_and(
                features[key],
                obscuration["valid_mask"],
            )

    start = time.perf_counter()
    segmentation = stage7_regions(features)
    stage7_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    strong_mask, regions = stage8_fusion(segmentation)
    stage8_ms = (time.perf_counter() - start) * 1000.0

    uncertain_mask = segmentation["uncertain_mask"]

    # Record the Stage 5 tile class under each region's center.
    if obscuration is not None:
        cols, rows = obscuration["grid"]
        image_h, image_w = bgr.shape[:2]

        for region in regions:
            cx, cy = region["centroid"]
            col = min(int(cx * cols / image_w), cols - 1)
            row = min(int(cy * rows / image_h), rows - 1)
            region["stage5_tile_class"] = str(
                obscuration["classes"][row, col]
            )

    overlay = make_stage8_overlay(
        bgr,
        strong_mask,
        uncertain_mask,
    )

    stage5_view_file = output_dir / f"stage5_tiles_{frame_id}.png"
    stage5_mask_file = output_dir / f"stage5_valid_mask_{frame_id}.png"
    stage6_file = output_dir / f"stage6_baseline_{frame_id}.png"
    stage7_file = output_dir / f"stage7_regions_{frame_id}.png"
    strong_file = output_dir / f"stage8_strong_{frame_id}.png"
    uncertain_file = output_dir / f"stage8_uncertain_{frame_id}.png"
    overlay_file = output_dir / f"stage8_overlay_{frame_id}.png"

    if obscuration is not None:
        save_image(stage5_view_file, make_stage5_view(bgr, obscuration))
        save_image(stage5_mask_file, obscuration["valid_mask"])

    save_image(stage6_file, features["baseline"])
    save_image(stage7_file, segmentation["kept"])
    save_image(strong_file, strong_mask)
    save_image(uncertain_file, uncertain_mask)
    save_image(overlay_file, overlay)

    strong_regions = sum(
        region["evidence"] == "STRONG"
        for region in regions
    )
    uncertain_regions = sum(
        region["evidence"] == "UNCERTAIN"
        for region in regions
    )
    rejected_regions = sum(
        region["evidence"] == "REJECTED"
        for region in regions
    )

    if obscuration is not None:
        stage5 = {
            "status": "COMPLETE",
            "altitude_m": float(altitude_m),
            "grid": list(obscuration["grid"]),
            "label": obscuration["label"],
            "usefulness": float(obscuration["usefulness"]),
            "smoke_tiles": obscuration["smoke_tiles"],
            "smoke_alarm": obscuration["smoke_tiles"] > 0,
            "shares": obscuration["shares"],
            "tile_classes": obscuration["classes"].tolist(),
            "mask_applied": APPLY_STAGE5_MASK,
            "processing_ms": float(stage5_ms),
            "tiles_file": str(stage5_view_file),
            "valid_mask_file": str(stage5_mask_file),
        }
    else:
        stage5 = {
            "status": "SKIPPED_TOO_LOW",
            "altitude_m": float(altitude_m),
            "processing_ms": float(stage5_ms),
        }

    return {
        "stage5": stage5,
        "stage6": {
            "candidate_pixels": int(
                np.count_nonzero(features["baseline"])
            ),
            "processing_ms": float(stage6_ms),
            "baseline_file": str(stage6_file),
        },
        "stage7": {
            "candidate_regions": len(regions),
            "candidate_pixels": int(
                np.count_nonzero(segmentation["kept"])
            ),
            "processing_ms": float(stage7_ms),
            "regions_file": str(stage7_file),
        },
        "stage8": {
            "strong_regions": int(strong_regions),
            "uncertain_regions": int(uncertain_regions),
            "rejected_regions": int(rejected_regions),
            "strong_pixels": int(
                np.count_nonzero(strong_mask)
            ),
            "uncertain_pixels": int(
                np.count_nonzero(uncertain_mask)
            ),
            "processing_ms": float(stage8_ms),
            "strong_mask_file": str(strong_file),
            "uncertain_mask_file": str(uncertain_file),
            "overlay_file": str(overlay_file),
        },
        "regions": [
            json_safe_region(region)
            for region in regions
        ],
    }



def prepare_existing_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    frame_number = get_next_frame_number()
    frame_id = f"{frame_number:06d}"

    frame_dir = DATA_ROOT / f"frame_{frame_id}"
    raw_dir = frame_dir / "raw"
    metadata_dir = frame_dir / "metadata"

    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rgb_file = raw_dir / f"rgb_{frame_id}.jpg"
    metadata_file = metadata_dir / f"frame_{frame_id}.json"

    shutil.copy2(image_path, rgb_file)

    height, width = image.shape[:2]

    metadata = {
        "frame_id": frame_id,
        "system_timestamp": datetime.now().astimezone().isoformat(
            timespec="milliseconds"
        ),
        "resolution": {
            "width": int(width),
            "height": int(height),
        },
        "rgb": {
            "source": "existing_image",
            "source_image": str(image_path),
            "image_file": str(rgb_file),
        },
    }

    metadata_file.write_text(json.dumps(metadata, indent=4))

    print(f"Using existing image: {image_path}")
    print(f"Frame {frame_id} created")

    return {
        "frame_id": frame_id,
        "image_file": rgb_file,
        "metadata_file": metadata_file,
        "metadata": metadata,
    }

def run_pipeline(image_path=None, force_quality=False, altitude_m=DEFAULT_ALTITUDE_M):
    camera = None
    pipeline_start = time.perf_counter()

    frame_id = None
    quality = None
    preprocessing = None
    dsp = None

    try:
        if image_path is None:
            camera = RGBCameraAcquisition()
            camera.start()

            print("\n1. Acquisition")
            capture = camera.capture()
        else:
            print("\n1. Existing image input")
            capture = prepare_existing_image(image_path)

        frame_id = capture["frame_id"]

        # Record acquisition time separately from DSP.
        acquisition_ms = (time.perf_counter() - pipeline_start) * 1000
        dsp_start = time.perf_counter()

        print("\n2. Quality screening")
        quality = evaluate_frame(frame_id)

        print("\n3. Preprocessing")
        preprocessing = preprocess_frame(frame_id, force=force_quality)

        if preprocessing["rgb"]["status"] in (
            "PROCESSED",
            "PROCESSED_QUALITY_OVERRIDE",
        ):
            print("\n4. Stage 5 - obscuration detection")
            print("5. Stage 6 - RGB feature analysis")
            print("6. Stage 7 - region analysis")
            print("7. Stage 8 - evidence fusion")

            dsp = run_stage5_to_8(
                frame_id,
                preprocessing,
                altitude_m,
            )
        else:
            print(
                "\nDSP stopped because the image "
                "did not pass quality screening."
            )

        # Total DSP time including intermediate file operations.
        dsp_wall_ms = (time.perf_counter() - dsp_start) * 1000

    finally:
        if camera is not None:
            camera.close()

    total_ms = (time.perf_counter() - pipeline_start) * 1000.0

    frame_dir = DATA_ROOT / f"frame_{frame_id}"
    metadata_file = (
        frame_dir
        / "metadata"
        / f"frame_{frame_id}.json"
    )

    metadata = json.loads(metadata_file.read_text())

    pipeline_result = {
        "status": (
            "COMPLETE_QUALITY_OVERRIDE"
            if (
                dsp is not None
                and preprocessing["rgb"].get("quality_override", False)
            )
            else (
                "COMPLETE"
                if dsp is not None
                else "STOPPED_QUALITY"
            )
        ),
        "acquisition_ms": float(acquisition_ms),
        "dsp_wall_ms": float(dsp_wall_ms),
        "total_pipeline_ms": float(total_ms),
    }

    if dsp is not None:
        pipeline_result["dsp"] = dsp

    metadata["pipeline"] = pipeline_result
    metadata_file.write_text(
        json.dumps(metadata, indent=4)
    )

    print("\nPipeline complete")
    print(f"Frame: {frame_id}")
    print(
        f"Quality: "
        f"{quality['rgb']['final_decision']}"
    )
    print(
        f"Preprocessing: "
        f"{preprocessing['rgb']['status']}"
    )

    if dsp is not None:
        stage5 = dsp["stage5"]
        if stage5["status"] == "COMPLETE":
            print(
                f"Stage 5: {stage5['label']} | "
                f"usefulness {stage5['usefulness']:.2f} | "
                f"thick-smoke tiles {stage5['smoke_tiles']}"
            )
        else:
            print("Stage 5: skipped (altitude too low)")
        print(
            f"Stage 6 candidates: "
            f"{dsp['stage6']['candidate_pixels']} pixels"
        )
        print(
            f"Stage 7 regions: "
            f"{dsp['stage7']['candidate_regions']}"
        )
        print(
            f"Stage 8: "
            f"{dsp['stage8']['strong_regions']} strong, "
            f"{dsp['stage8']['uncertain_regions']} uncertain, "
            f"{dsp['stage8']['rejected_regions']} rejected"
        )

    print(f"Total pipeline time: {total_ms:.1f} ms")

    return {
        "frame_id": frame_id,
        "quality": quality,
        "preprocessing": preprocessing,
        "dsp": dsp,
        "acquisition_ms": acquisition_ms,
        "dsp_wall_ms": dsp_wall_ms,
        "total_pipeline_ms": total_ms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "image_path",
        nargs="?",
        help="Optional existing RGB image instead of camera capture",
    )
    parser.add_argument(
        "--force-quality",
        action="store_true",
        help="Continue preprocessing/DSP even if quality rejects the image",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=DEFAULT_ALTITUDE_M,
        help="Balloon altitude in meters for Stage 5 (default 25000)",
    )
    args = parser.parse_args()

    run_pipeline(
        image_path=args.image_path,
        force_quality=args.force_quality,
        altitude_m=args.altitude,
    )
