from datetime import datetime
import json
from pathlib import Path

from picamera2 import Picamera2


RGB_CAMERA = 0
FULL_RESOLUTION = (4056, 3040)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"


def json_safe(value):
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return list(value)
    return str(value)


def extract_metadata(metadata):
    keys = [
        "SensorTimestamp",
        "ExposureTime",
        "AnalogueGain",
        "DigitalGain",
        "ColourGains",
        "FrameDuration",
        "Lux",
        "ScalerCrop",
    ]
    return {key: json_safe(metadata.get(key)) for key in keys}


def get_next_frame_number():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    frame_numbers = []
    for folder in DATA_ROOT.glob("frame_*"):
        try:
            frame_numbers.append(int(folder.name.split("_")[1]))
        except (IndexError, ValueError):
            pass

    return max(frame_numbers, default=0) + 1


class RGBCameraAcquisition:
    def __init__(self):
        self.camera = Picamera2(RGB_CAMERA)
        self.started = False

    def start(self):
        config = self.camera.create_preview_configuration(
            main={
                "size": FULL_RESOLUTION,
                "format": "RGB888",
            },
            buffer_count=4,
            queue=False,
        )

        self.camera.configure(config)
        self.camera.start()
        self.started = True

        print(f"RGB camera started on CAM{RGB_CAMERA}")

    def capture(self):
        if not self.started:
            raise RuntimeError("Camera has not been started.")

        frame_number = get_next_frame_number()
        frame_id = f"{frame_number:06d}"

        frame_dir = DATA_ROOT / f"frame_{frame_id}"
        raw_dir = frame_dir / "raw"
        metadata_dir = frame_dir / "metadata"

        raw_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        image_file = raw_dir / f"rgb_{frame_id}.jpg"
        metadata_file = metadata_dir / f"frame_{frame_id}.json"

        request = self.camera.capture_request()

        try:
            camera_metadata = request.get_metadata()
            request.save("main", str(image_file))
        finally:
            request.release()

        acquisition_metadata = {
            "frame_id": frame_id,
            "system_timestamp": datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            ),
            "resolution": {
                "width": FULL_RESOLUTION[0],
                "height": FULL_RESOLUTION[1],
            },
            "rgb": {
                "camera_index": RGB_CAMERA,
                "image_file": str(image_file),
                "camera_metadata": extract_metadata(camera_metadata),
            },
        }

        metadata_file.write_text(
            json.dumps(acquisition_metadata, indent=4)
        )

        print(f"Frame {frame_id} captured")
        print(f"Image: {image_file}")
        print(f"Metadata: {metadata_file}")

        return {
            "frame_id": frame_id,
            "image_file": image_file,
            "metadata_file": metadata_file,
            "metadata": acquisition_metadata,
        }

    def close(self):
        if self.started:
            self.camera.stop()

        self.camera.close()
        self.started = False
        print("RGB camera closed")


if __name__ == "__main__":
    camera = RGBCameraAcquisition()

    try:
        camera.start()
        camera.capture()
    finally:
        camera.close()
