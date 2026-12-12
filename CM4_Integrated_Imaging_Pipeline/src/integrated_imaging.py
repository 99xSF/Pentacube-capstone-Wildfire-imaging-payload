
"""
CM4 Integrated Imaging Pipeline

1. RGB image acquisition
2. Quality screening
3. Preprocessing
4. DSP Stages 5-8
5. JPEG compression
6. SPI communication with STM32
7. Performance logging

Can be run manually or continuously while waiting
for an STM32 capture trigger on GPIO17.
"""

import argparse
import json
import time
import traceback

from datetime import datetime
from pathlib import Path

from pipeline import run_pipeline
from compression import compress_image


# This copy runs from its own folder (for example CM4_Integrated_Imaging_Pipeline), so frames,
# results and logs are saved there, not in the previous development directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
LOG_ROOT = PROJECT_ROOT / "logs"

# STM32 PD6 -> CM4 GPIO17.
TRIGGER_PIN = 17

# Maximum allowed DSP and compression time.
MAX_DSP_MS = 5000


def save_log(result):

    # Keep the results from every test instead of
    # overwriting the previous test results.
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    log_file = LOG_ROOT / "integration_results.jsonl"

    with log_file.open("a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"Results saved to: {log_file}")


def process_image(image_path=None,
                  force_quality=False,
                  transmit=False):

    start_time = time.perf_counter()

    result = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "force_quality_enabled": force_quality,
        "transmission_enabled": transmit,
        "status": "STARTED",
    }

    try:

        # Run the existing acquisition and DSP pipeline.
        # If an image path is provided, use that image
        # instead of capturing a new one.
        pipeline_result = run_pipeline(
            image_path=image_path,
            force_quality=force_quality
        )

        frame_id = pipeline_result["frame_id"]
        frame_dir = DATA_ROOT / f"frame_{frame_id}"

        quality = pipeline_result["quality"]["rgb"]
        preprocessing = pipeline_result["preprocessing"]["rgb"]
        dsp = pipeline_result["dsp"]

        # Save the original quality decision even when
        # we force an image through for testing.
        result.update({
            "frame_id": frame_id,
            "quality_decision": quality["final_decision"],
            "quality_flags": quality["quality_flags"],
            "quality_override": preprocessing.get(
                "quality_override", False
            ),
            "acquisition_ms": pipeline_result["acquisition_ms"],
            "quality_ms": quality["quality_processing_ms"],
            "preprocessing_ms": preprocessing["preprocessing_ms"],
            "dsp_wall_ms": pipeline_result["dsp_wall_ms"],
            "pipeline_ms": pipeline_result["total_pipeline_ms"],
        })

        # Do not compress or send rejected images unless
        # the quality override allowed DSP to continue.
        if dsp is None:

            result["status"] = "STOPPED_QUALITY"

            print("Image rejected by quality screening")

            return result

        # Record the Stage 5 obscuration results.
        stage5 = dsp["stage5"]
        result.update({
            "stage5_ms": stage5["processing_ms"],
            "stage5_label": stage5.get("label"),
            "stage5_usefulness": stage5.get("usefulness"),
            "stage5_smoke_tiles": stage5.get("smoke_tiles"),
            "stage5_smoke_alarm": stage5.get("smoke_alarm"),
        })

        # Record the processing time for each DSP stage.
        result.update({
            "stage6_ms": dsp["stage6"]["processing_ms"],
            "stage7_ms": dsp["stage7"]["processing_ms"],
            "stage8_ms": dsp["stage8"]["processing_ms"],
            "strong_regions": dsp["stage8"]["strong_regions"],
            "uncertain_regions": dsp["stage8"]["uncertain_regions"],
            "rejected_regions": dsp["stage8"]["rejected_regions"],
        })

        # Use the Stage 8 overlay as the image that
        # will be compressed and sent to the STM32.
        overlay_file = Path(
            dsp["stage8"]["overlay_file"]
        )

        delivery_file = (
            frame_dir / "delivery" / f"rgb_{frame_id}.jpg"
        )

        compression = compress_image(
            overlay_file,
            delivery_file
        )

        result["compression"] = compression

        # Compare the final compressed JPEG with the
        # original image captured by the camera.
        raw_file = (
            frame_dir / "raw" / f"rgb_{frame_id}.jpg"
        )

        raw_bytes = raw_file.stat().st_size

        result["raw_image_bytes"] = raw_bytes

        result["raw_to_delivery_reduction_percent"] = (
            1 - compression["compressed_bytes"] / raw_bytes
        ) * 100

        # Check the 5-second processing requirement.
        # Acquisition and SPI transfer are measured separately.
        processing_ms = (
            pipeline_result["dsp_wall_ms"]
            + compression["compression_ms"]
        )

        result["dsp_and_compression_ms"] = processing_ms

        result["processing_time_pass"] = (
            processing_ms <= MAX_DSP_MS
        )

        # Only send the image if SPI transmission
        # was enabled when running the program.
        if transmit:

            from spi_transfer import send_image

            transfer = send_image(delivery_file)

            result["spi_transfer"] = transfer

            if transfer["flash_confirmed"]:
                result["status"] = "COMPLETE"
            else:
                result["status"] = "TRANSFER_FAILED"

        else:
            result["status"] = "DSP_COMPRESSION_COMPLETE"

        return result

    except Exception as error:

        result["status"] = "ERROR"
        result["error"] = str(error)

        traceback.print_exc()

        return result

    finally:

        # Record the total time for the entire operation,
        # including acquisition and communication if enabled.
        result["end_to_end_seconds"] = (
            time.perf_counter() - start_time
        )

        print("\n" + "=" * 60)
        print("INTEGRATED IMAGING RESULTS")
        print("=" * 60)

        print(json.dumps(result, indent=4))

        # Save the results even if the test fails.
        save_log(result)


def listen_for_trigger(force_quality=False,
                       transmit=False):

    from gpiozero import Button

    # Wait for a HIGH signal from the STM32.
    trigger = Button(
        TRIGGER_PIN,
        pull_up=False,
        bounce_time=0.05
    )

    print("STM32 -> CM4 INTEGRATED IMAGING")
    print("Listening on GPIO17")
    print(f"Force quality: {force_quality}")
    print(f"SPI transmission: {transmit}")

    try:

        while True:

            print("\nWaiting for STM32 trigger...", flush=True)

            trigger.wait_for_press()

            # Wait until the signal returns LOW so
            # that one pulse only captures one image.
            trigger.wait_for_release()

            print("STM32 capture signal received!", flush=True)

            # Complete the current image before
            # waiting for another capture signal.
            process_image(
                force_quality=force_quality,
                transmit=transmit
            )

    finally:

        trigger.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        help="Use an existing image instead of the camera"
    )

    parser.add_argument(
        "--force-quality",
        action="store_true",
        help="Force rejected images through DSP for testing"
    )

    parser.add_argument(
        "--send",
        action="store_true",
        help="Send the compressed image to STM32"
    )

    parser.add_argument(
        "--listen",
        action="store_true",
        help="Continuously wait for STM32 capture triggers"
    )

    args = parser.parse_args()

    if args.listen and args.image is not None:
        parser.error("--listen cannot be used with --image")

    if args.listen:

        listen_for_trigger(
            force_quality=args.force_quality,
            transmit=args.send
        )

    else:

        result = process_image(
            image_path=args.image,
            force_quality=args.force_quality,
            transmit=args.send
        )

        raise SystemExit(
            0 if result["status"] in (
                "COMPLETE",
                "DSP_COMPRESSION_COMPLETE"
            ) else 1
        )
