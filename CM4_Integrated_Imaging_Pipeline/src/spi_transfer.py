
"""
CM4 to STM32 Image Communication

CM4:   SPI0 Master
STM32: SPI2 Slave

Sends the compressed RGB image from the DSP pipeline
to the STM32, where it is stored in flash memory.

Communication protocol:
    1. Send a 12-byte image header.
    2. Send the image in 512-byte chunks.
    3. Wait for STM32 to save the image.
    4. Receive PASS/FAIL and CRC32 from STM32.
"""

import argparse
import struct
import time
import zlib
from pathlib import Path

import spidev


# SPI configuration for communication with the STM32.
SPI_BUS = 0
SPI_DEVICE = 0
SPI_MODE = 0
SPI_SPEED = 1_000_000

# STM32 receives the image in 512-byte chunks.
CHUNK_SIZE = 512

# Maximum compressed image size based on our requirement.
MAX_IMAGE_BYTES = 500_000

# Delays to give the STM32 enough time to receive
# the data and write the image to flash.
HEADER_DELAY = 0.100
FRAME_DELAY = 0.100
REPLY_WAIT = 6.0


def send_image(image_path):

    # Read the compressed JPEG as bytes since we are
    # transferring the actual image file over SPI.
    image_path = Path(image_path)
    image = image_path.read_bytes()

    image_size = len(image)

    # Check that the file starts with the JPEG identifier.
    if not image.startswith(b"\xff\xd8"):
        raise ValueError("Input is not a JPEG image")

    # Make sure the compressed image meets our size requirement.
    if not 0 < image_size <= MAX_IMAGE_BYTES:
        raise ValueError("Invalid compressed image size")

    # Calculate the CRC32 of the original compressed image.
    # We will compare this with the CRC calculated by the STM32
    # to check if the image was corrupted during transfer.
    image_crc = zlib.crc32(image) & 0xFFFFFFFF

    # Calculate how many 512-byte chunks are needed
    # to transfer the entire image.
    total_chunks = (
        image_size + CHUNK_SIZE - 1
    ) // CHUNK_SIZE

    # Create the 12-byte header that the STM32 expects:
    # First 4 bytes: IMG1 identifier
    # Next 4 bytes: total image size
    # Last 4 bytes: image CRC32
    #
    # Little-endian format matches the STM32 implementation.
    header = struct.pack(
        "<4sII",
        b"IMG1",
        image_size,
        image_crc
    )

    print("=" * 60)
    print("CM4 -> STM32 IMAGE TRANSFER")
    print("=" * 60)

    print(f"Image: {image_path.name}")
    print(f"Image size: {image_size:,} bytes")
    print(f"CM4 CRC32: {image_crc:08X}")
    print(f"Total chunks: {total_chunks}")

    spi = spidev.SpiDev()

    try:

        # Open SPI0 using CE0 (GPIO8) as chip select.
        spi.open(SPI_BUS, SPI_DEVICE)

        # Match the SPI configuration used by the STM32.
        spi.mode = SPI_MODE
        spi.bits_per_word = 8
        spi.max_speed_hz = SPI_SPEED

        print("\nCM4 SPI0 initialized")
        print(f"SPI clock: {SPI_SPEED:,} Hz")

        # Start timing before sending any image data.
        start_time = time.monotonic()

        # Send the header first so that the STM32 knows
        # how many bytes it needs to receive.
        spi.xfer2(list(header))

        # Give the STM32 time to process the header and
        # prepare to receive the first image chunk.
        time.sleep(HEADER_DELAY)

        print("Image header sent")
        print("Transferring image...")

        for sequence in range(total_chunks):

            # Get the next 512 bytes of the image.
            offset = sequence * CHUNK_SIZE

            chunk = image[
                offset:offset + CHUNK_SIZE
            ]

            # The last chunk may have fewer than 512 bytes.
            # Pad the remaining bytes with zeros because
            # STM32 expects exactly 512 bytes per transfer.
            chunk = chunk.ljust(
                CHUNK_SIZE, b"\x00"
            )

            # Send each chunk as a separate SPI transaction.
            # This allows chip select to return HIGH
            # between each chunk.
            spi.xfer2(list(chunk))

            # Keep track of the actual image bytes sent,
            # excluding any padding in the last chunk.
            sent = min(
                offset + CHUNK_SIZE,
                image_size
            )

            # Print progress every 50 chunks instead of
            # printing after every SPI transaction.
            if (
                (sequence + 1) % 50 == 0
                or sent == image_size
            ):
                print(
                    f"Sent {sent:,}/{image_size:,} bytes",
                    flush=True
                )

            # The STM32 is writing the received image data
            # to flash while we are still sending chunks.
            # Wait 50 ms between chunks so that its image
            # queue does not fill up too quickly.
            if sequence + 1 < total_chunks:
                time.sleep(FRAME_DELAY)

        # After the last chunk, the STM32 still needs to
        # finish writing and closing the image file.
        print("\nWaiting for STM32 flash confirmation...")

        time.sleep(REPLY_WAIT)

        # Since the CM4 is the SPI master, we need to
        # generate the clock for the STM32 to respond.
        # Send 8 dummy bytes to receive its final response.
        response = bytes(
            spi.xfer2([0] * 8)
        )

        elapsed_time = time.monotonic() - start_time

        if len(response) != 8:
            raise RuntimeError("Incomplete STM32 response")

        # First 4 bytes contain PASS or FAIL.
        stm32_status = response[:4]

        # Last 4 bytes contain the CRC32 calculated
        # by the STM32 from the received image.
        stm32_crc = struct.unpack(
            "<I", response[4:8]
        )[0]

        # Both CRC values should be the same if the
        # image was transferred without corruption.
        crc_match = stm32_crc == image_crc

        # The transfer is only successful if the STM32
        # confirms flash storage AND the CRC values match.
        success = (
            stm32_status == b"PASS"
            and crc_match
        )

        # Calculate effective throughput using the actual
        # image size and total transfer time, including delays.
        throughput = (
            image_size / 1024 / elapsed_time
        )

        print("\n" + "=" * 60)
        print("IMAGE TRANSFER RESULTS")
        print("=" * 60)

        print(f"Image: {image_path.name}")
        print(f"Image bytes sent: {image_size:,}")
        print(f"Chunks sent: {total_chunks}")

        print(f"STM32 response: {stm32_status!r}")
        print(f"Raw response: {response.hex(' ')}")

        print(f"CM4 CRC32:   {image_crc:08X}")
        print(f"STM32 CRC32: {stm32_crc:08X}")
        print(f"CRC match: {crc_match}")

        print(f"Transfer time: {elapsed_time:.2f} s")
        print(f"Throughput: {throughput:.2f} KiB/s")

        if success:
            print("PASS: Image transferred and saved to flash")
        else:
            print("FAIL: Image transfer or flash storage failed")

        # Keep the image on the CM4 during testing so
        # that we can compare it with the stored image
        # and resend it if the transfer fails.
        print("Local image retained")

        # Return the results so that integrated_imaging.py
        # can record the communication metrics along with
        # the acquisition and DSP metrics.
        return {
            "image_file": str(image_path),
            "image_bytes": image_size,
            "chunks_sent": total_chunks,
            "cm4_crc32": f"{image_crc:08X}",
            "stm32_crc32": f"{stm32_crc:08X}",
            "crc_match": crc_match,
            "stm32_status": stm32_status.decode(
                "ascii", errors="replace"
            ),
            "raw_reply": response.hex(),
            "flash_confirmed": success,
            "transfer_seconds": elapsed_time,
            "throughput_kib_s": throughput,
        }

    finally:

        # Close the SPI connection even if an error occurs.
        spi.close()


# Allow us to test SPI communication independently
# without running image acquisition or the DSP pipeline.
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the compressed JPEG image"
    )

    args = parser.parse_args()

    result = send_image(args.image)

    # Return exit code 0 for success and 1 for failure.
    raise SystemExit(
        0 if result["flash_confirmed"] else 1
    )
