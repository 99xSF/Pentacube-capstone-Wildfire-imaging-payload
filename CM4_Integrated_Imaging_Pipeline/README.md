# CM4 Integrated Imaging Pipeline

Pentacube Capstone — Wildfire Imaging Payload

This subsystem runs onboard a Raspberry Pi Compute Module 4 (CM4). It acquires RGB imagery, assesses image quality, identifies obscuration and potential fire regions, and compresses an annotated image for optional transfer to the STM32 SCI board. The final prototype uses RGB imagery only.

## Architecture

| Component | Implementation |
| --- | --- |
| Acquisition | `acquisition.py`: Raspberry Pi HQ camera (IMX477), 4056 × 3040, or an existing image via the pipeline |
| Quality screening | `quality.py`: blur, exposure and noise assessment |
| Preprocessing | `preprocessing.py`: aspect-ratio-preserving resize within 1280 × 960, conditional denoising, luminance normalization and CLAHE; saves color reference and enhanced analysis images |
| Stage 5 | `stage5_obscuration.py`: tile-based CNN for clear, thin haze, thick smoke and cloud; supplies visibility and smoke masks |
| Stage 6 | `stage6_rgb.py`: RGB-derived HSV/YCrCb features, brightness, saturation and texture |
| Stage 7 | `stage7_regions.py`: morphological filtering, connected components and region measurements |
| Stage 8 | `stage8_fusion.py` and `stage8_overlay.py`: strong, uncertain and rejected fire evidence; green and orange overlays |
| Compression | `compression.py`: JPEG Q85, with Q75/Q60 fallback; maximum 500,000 bytes |
| Integration | `pipeline.py` and `integrated_imaging.py`: orchestration, timing, outputs and optional GPIO trigger |
| Communication | `spi_transfer.py`: SPI master, 1 MHz, mode 0, 512-byte chunks, CRC32 confirmation |

The current implementation uses the resized color-reference image for Stages 5–8. Stage 5 masking is enabled for the Stage 6 baseline and strict brightness/saturation masks before region analysis. The enhanced image is saved separately. The integrated entry point uses a default altitude of 25,000 m for Stage 5, not a live altitude measurement; `pipeline.py` accepts a configurable altitude.

## Installation on the CM4

Target environment: Raspberry Pi OS / Debian 13, 64-bit ARM, Python 3.13. The camera stack and hardware interfaces are supplied by Raspberry Pi OS. The following is a proposed clean-install procedure based on the development environment; it has not yet been verified from a fresh clone.

From the repository root, on the CM4:

```bash
cd CM4_Integrated_Imaging_Pipeline
sudo apt update
sudo apt install python3-venv python3-picamera2 python3-opencv python3-numpy python3-gpiozero python3-spidev python3-lgpio
python3 -m venv --system-site-packages venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -c "import cv2, numpy, picamera2, gpiozero, spidev; from ai_edge_litert.interpreter import Interpreter; print('Imports OK')"
```

Enable SPI through Raspberry Pi configuration if using communication; check camera detection and GPIO permissions on the target board. Picamera2 is imported even for existing-image tests, so the Raspberry Pi camera software must be installed for this version. No camera or STM32 needs to be connected for the file-input DSP test, assuming the required software imports succeed.

Observed development versions: LiteRT 2.4.1, NumPy 2.2.4, OpenCV 4.10.0, Picamera2 0.3.38, gpiozero 2.0.1, spidev 3.6, lgpio 0.2.2.0. OS-managed versions may vary; avoid replacing the OS NumPy/OpenCV/camera stack unnecessarily. The LiteRT fallback to `tflite_runtime` is present in source but is not required when LiteRT is installed.

## Running the pipeline

Run commands from `CM4_Integrated_Imaging_Pipeline/` on the CM4.

```bash
# Existing image, normal quality screening
venv/bin/python src/integrated_imaging.py --image /path/to/image.jpg

# Testing only: continue even if quality screening rejects the input
venv/bin/python src/integrated_imaging.py --image /path/to/image.jpg --force-quality

# Acquire an image from the attached camera
venv/bin/python src/integrated_imaging.py

# Process an image and transmit the compressed result to STM32
venv/bin/python src/integrated_imaging.py --image /path/to/image.jpg --send

# Wait for an external GPIO17 capture trigger and transmit each result
venv/bin/python src/integrated_imaging.py --listen --send

# DSP-only entry point with an explicit Stage 5 altitude (meters)
venv/bin/python src/pipeline.py --image /path/to/image.jpg --altitude 20000
```

`--force-quality` is a test override, not a normal flight requirement. `--listen` cannot be combined with `--image`. `--send` requires a compatible STM32 receiver; omit it for DSP-only execution.

## Model files

Keep both files in `models/` with their original filenames:

- `stage5_smoke_cloud_cnn_s2_swir_4class_slim.tflite`
- `stage5_smoke_cloud_cnn_s2_swir_4class_slim_settings.json`

The configuration declares four classes and 96 × 96 model inputs. The model was developed using Sentinel-2 imagery; its training-domain metrics should not be interpreted as demonstrated performance on HAB RGB images. The current inference is RGB only. Verify redistribution permission for model weights and associated training data before making the repository public.

## Outputs

Each execution creates a sequential frame directory; logs are appended rather than overwritten.

```text
data/frame_000001/
  raw/              # acquired/input image
  metadata/         # frame metadata, quality and DSP results
  preprocessed/     # color reference and analysis image
  dsp/              # tile visualization, masks, regions and final overlay
  delivery/         # compressed annotated JPEG (integrated entry point)
logs/integration_results.jsonl
```

Generated data, logs and virtual environments are excluded from Git. Frame directories are created automatically. View the latest integration log:

```bash
tail -n 1 logs/integration_results.jsonl | venv/bin/python -m json.tool
```

## Performance and validation

Design constraints: final JPEG ≤500,000 bytes; quality screening, preprocessing, DSP and compression ≤5 seconds as measured by the integrated processing-time check. Acquisition and SPI transfer are separate from that timing check. Compression fails if none of the supported JPEG quality settings meets the size limit.

A prior RGB-only Stages 6–8 evaluation used 100 randomly selected fire images and 100 non-fire images from the [Forest Fire, Smoke and Non-Fire Image Dataset](https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset). Both the strict (STRONG only) and inclusive (STRONG or UNCERTAIN) image-level classification rules were correct on the same 185 of 200 images: 99 fire and 86 non-fire (92.5% joint correctness). This result does not establish the accuracy of the full Stage 5–8 pipeline or pixel-level fire perimeter/area accuracy. The 185 correctly classified images were also selected for demonstration, not an independent validation set.

Known limitations include RGB-only observations, camera focus limitations, limited representative high-altitude wildfire imagery, and unverified spatial accuracy. The model and DSP outputs identify potential fire evidence rather than providing operationally certified wildfire boundaries.
