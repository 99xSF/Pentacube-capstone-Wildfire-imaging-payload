
"""
JPEG Compression

Compresses the processed RGB image before sending it
to the STM32.

The image has already been resized during preprocessing,
so no additional resizing is done here.

Requirements:
    Maximum image size: 500,000 bytes
    Default JPEG quality: Q85
"""

import cv2
import time
from pathlib import Path


MAX_JPEG_BYTES = 500_000

# Start at Q85 and only reduce the quality further
# if the image exceeds our size requirement.
JPEG_QUALITIES = (85, 75, 60)


def compress_image(input_path, output_path):

    start_time = time.perf_counter()

    input_path = Path(input_path)
    output_path = Path(output_path)

    # Read the processed image from the DSP pipeline.
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError("Could not read processed image")

    original_size = input_path.stat().st_size
    height, width = image.shape[:2]

    for quality in JPEG_QUALITIES:

        # Encode the image as a JPEG without changing
        # the resolution of the processed image.
        okay, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

        if not okay:
            continue

        compressed_size = encoded.nbytes

        # Only save the image if it meets our
        # maximum image size requirement.
        if compressed_size <= MAX_JPEG_BYTES:

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path.write_bytes(encoded.tobytes())

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            reduction = (
                1 - compressed_size / original_size
            ) * 100

            print("\nJPEG COMPRESSION RESULTS")
            print(f"Resolution: {width}x{height}")
            print(f"JPEG quality: Q{quality}")
            print(f"Input size: {original_size:,} bytes")
            print(f"Output size: {compressed_size:,} bytes")
            print(f"Size reduction: {reduction:.2f}%")
            print(f"Compression time: {elapsed_ms:.2f} ms")
            print("PASS: Image size requirement met")

            # Return compression metrics for the
            # integrated pipeline performance log.
            return {
                "status": "PASS",
                "output_file": str(output_path),
                "width": width,
                "height": height,
                "original_bytes": original_size,
                "compressed_bytes": compressed_size,
                "jpeg_quality": quality,
                "compression_ms": elapsed_ms,
                "reduction_percent": reduction,
            }

    raise RuntimeError(
        "JPEG exceeds the 500,000-byte size requirement"
    )
