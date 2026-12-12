"""
Stage 5 - Obscuration detection (slim CNN)

What it does:
    Cuts the photo into tiles of about 560 m of ground and classifies each tile
    as clear, thin haze, thick smoke or cloud with the slim CNN. From the tiles it
    gives a whole-photo label, a usefulness score, the number of thick-smoke
    tiles (the smoke alarm) and a mask of where the ground can be seen.

Input:
    bgr         the color_reference image from preprocessing (not the enhanced
                analysis image), any size, as long as it is the whole camera view
    altitude_m  balloon altitude in meters; sets how many tiles the photo is cut into

Output (dictionary):
    label        "clear", "partially obscured" or "heavily obscured"
    usefulness   0 to 1: share of clear tiles + 0.5 x share of partially obscured tiles
    smoke_tiles  number of thick-smoke tiles
    classes      class of every tile (rows x cols)
    valid_mask   255 where the ground can be seen (clear or thin haze), same size as bgr
    smoke_mask   255 on thick-smoke tiles, same size as bgr
    level_map    0 clear, 1 partially obscured, 2 heavily obscured, same size as bgr
    Returns None below about 2 km, where the photo is smaller than one tile.

Results so far:
    Sentinel-2 test photos: 86.1% of labeled tiles right, missed smoke 142 of 702.
    CM4, 1 core: 0.48 s per photo, 0.599 A peak.

Usable: yes. Trained on Sentinel-2 satellite images, not yet tested on our camera.

Files needed in the models folder next to src (for example CM4_Integrated_Imaging_Pipeline/models/):
    stage5_smoke_cloud_cnn_s2_swir_4class_slim.tflite
    stage5_smoke_cloud_cnn_s2_swir_4class_slim_settings.json
"""

import json
from pathlib import Path

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter


# The model files are in the models folder next to src.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_NAME = "stage5_smoke_cloud_cnn_s2_swir_4class_slim"

# Used until the real altitude is passed in from flight data.
DEFAULT_ALTITUDE_M = 25000

# CPU cores for the model. 1 = lowest peak current (0.599 A in testing).
CORES = 1

# Camera: Raspberry Pi HQ camera (IMX477) with the 35 mm lens.
FOCAL_MM = 35.0
PIXEL_UM = 1.55
SENSOR_PX = (4056, 3040)

LEVELS = ["clear", "partially obscured", "heavily obscured"]

_model = None


def load_model():
    """Load the slim CNN once and reuse it for every photo."""
    global _model

    if _model is not None:
        return _model

    model_file = MODEL_DIR / f"{MODEL_NAME}.tflite"
    settings_file = MODEL_DIR / f"{MODEL_NAME}_settings.json"

    for path in (model_file, settings_file):
        if not path.exists():
            raise FileNotFoundError(
                f"Stage 5 model file missing: {path}"
            )

    settings = json.loads(settings_file.read_text())

    interpreter = Interpreter(
        model_path=str(model_file),
        num_threads=CORES,
    )
    interpreter.allocate_tensors()

    classes = settings["class_names"]

    _model = {
        "interpreter": interpreter,
        "input": interpreter.get_input_details()[0]["index"],
        "output": interpreter.get_output_details()[0]["index"],
        "classes": classes,
        "input_px": int(settings["image_size"]),   # 96 px model input
        "tile_px": int(settings["patch_px"]),      # 56 px = 560 m at 10 m per pixel
        "level": np.array([
            LEVELS.index(settings["visibility"][name])
            for name in classes
        ]),
        "smoke_index": classes.index(
            settings.get("smoke_alarm_class", "thick smoke")
        ),
    }

    return _model


def tile_grid(altitude_m, tile_px):
    """Number of tile columns and rows that fit the photo at this altitude."""
    meters_per_pixel = altitude_m * PIXEL_UM * 1e-6 / (FOCAL_MM * 1e-3)
    tile_m = tile_px * 10.0

    cols = int(meters_per_pixel * SENSOR_PX[0] / tile_m + 0.5)
    rows = int(meters_per_pixel * SENSOR_PX[1] / tile_m + 0.5)

    return cols, rows


def stage5_obscuration(bgr, altitude_m=DEFAULT_ALTITUDE_M):
    model = load_model()

    tile_px = model["tile_px"]
    input_px = model["input_px"]

    cols, rows = tile_grid(altitude_m, tile_px)

    if cols < 1 or rows < 1:
        return None

    # Shrink the photo to 10 m per pixel, like the training images.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    small = cv2.resize(
        rgb,
        (cols * tile_px, rows * tile_px),
        interpolation=cv2.INTER_AREA,
    )

    classes = np.zeros((rows, cols), dtype=int)

    for r in range(rows):
        for c in range(cols):
            tile = small[
                r * tile_px:(r + 1) * tile_px,
                c * tile_px:(c + 1) * tile_px,
            ]

            # Enlarge the tile to the model input size.
            tile = cv2.resize(
                tile,
                (input_px, input_px),
                interpolation=cv2.INTER_CUBIC,
            )

            model["interpreter"].set_tensor(
                model["input"],
                tile[None].astype(np.float32),
            )
            model["interpreter"].invoke()

            probabilities = model["interpreter"].get_tensor(
                model["output"]
            )[0]

            classes[r, c] = int(probabilities.argmax())

    level = model["level"][classes]

    clear = float(np.mean(level == 0))
    partial = float(np.mean(level == 1))
    heavy = float(np.mean(level == 2))

    if heavy >= 0.5:
        label = "heavily obscured"
    elif clear >= 0.5:
        label = "clear"
    else:
        label = "partially obscured"

    # Masks at the same size as the input photo, so later stages can use them directly.
    h, w = bgr.shape[:2]

    def to_photo_size(grid):
        return cv2.resize(
            grid.astype(np.uint8),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )

    level_map = to_photo_size(level)
    smoke = classes == model["smoke_index"]

    return {
        "label": label,
        "usefulness": clear + 0.5 * partial,
        "smoke_tiles": int(np.count_nonzero(smoke)),
        "shares": {
            "clear": clear,
            "partially obscured": partial,
            "heavily obscured": heavy,
        },
        "grid": (cols, rows),
        "classes": np.array(model["classes"])[classes],
        "level_map": level_map,
        "valid_mask": np.where(level_map < 2, 255, 0).astype(np.uint8),
        "smoke_mask": to_photo_size(smoke) * 255,
    }


def make_stage5_view(bgr, result, alpha=0.45):
    """Photo with each tile tinted by its class, for checking Stage 5 by eye."""
    colors = {
        "clear": (0, 170, 0),            # green
        "thin haze": (0, 200, 255),      # yellow
        "thick smoke": (0, 0, 220),      # red
        "cloud": (230, 230, 230),        # white
    }

    h, w = bgr.shape[:2]
    cols, rows = result["grid"]

    tint = np.zeros((rows, cols, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            tint[r, c] = colors[result["classes"][r, c]]

    tint = cv2.resize(tint, (w, h), interpolation=cv2.INTER_NEAREST)

    view = cv2.addWeighted(bgr, 1 - alpha, tint, alpha, 0)

    # Tile borders.
    for c in range(1, cols):
        x = round(c * w / cols)
        cv2.line(view, (x, 0), (x, h - 1), (40, 40, 40), 1)
    for r in range(1, rows):
        y = round(r * h / rows)
        cv2.line(view, (0, y), (w - 1, y), (40, 40, 40), 1)

    return view
