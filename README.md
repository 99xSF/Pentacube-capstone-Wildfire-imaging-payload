# Pentacube | Wildfire Imaging Payload

**University of Virginia · Electrical and Computer Engineering Capstone · 2026–2027**

## Project Overview

Pentacube is a compact, high-altitude RGB imaging payload designed to support wildfire monitoring and situational awareness. The project combines custom electronics, embedded computing, digital signal processing, and stabilized imaging to identify potential wildfire regions onboard the payload.

Instead of transmitting large volumes of unprocessed imagery, the imaging subsystem generates compressed, annotated images for bandwidth-constrained environments.

## System Architecture

| Subsystem | Function |
|---|---|
| CM4 and Camera | RGB image acquisition, quality screening, onboard wildfire analysis, and compression |
| SCI Board | Custom electronics, power distribution, and subsystem interfacing |
| STM32 Firmware | Image acquisition control, communication, and image storage |
| Mechanical Gimbal | Camera stabilization and positioning |
| Gimbal Firmware | Gimbal control and positioning logic |

## CM4 Integrated Imaging Pipeline

The Raspberry Pi Compute Module 4 serves as the primary image processing unit. The integrated software includes RGB acquisition, quality screening, preprocessing, CNN-based obscuration analysis, RGB color and texture feature extraction, morphological filtering, connected-component analysis, region-level evidence fusion, JPEG compression, and SPI communication.

```mermaid
flowchart TD
    A[RGB Image Acquisition] --> B[Image Quality Screening]
    B --> C[Preprocessing]
    C --> D[Stage 5: Obscuration Analysis]
    D --> E[Stage 6: RGB Feature Extraction]
    E --> F[Stage 7: Region Segmentation]
    F --> G[Stage 8: Evidence Fusion]
    G --> H[Annotated Image]
    H --> I[JPEG Compression]
    I --> J[Optional SPI Transfer to STM32]
```

### Imaging Subsystem Specifications

| Parameter | Specification |
|---|---|
| Processing platform | Raspberry Pi Compute Module 4 |
| Imaging modality | RGB |
| Camera | Sony IMX477, 4056 × 3040 pixels |
| Maximum processed image size | 500,000 bytes |
| Processing and compression time target | ≤ 5 seconds |
| CM4-to-STM32 interface | SPI |
| Verified SPI clock frequency | 1 MHz |

## RGB Detection Validation

Stages 6–8 were evaluated using 200 randomly selected images from the [Forest Fire, Smoke and Non-Fire Image Dataset](https://www.kaggle.com/datasets/amerzishminha/forest-fire-smoke-and-non-fire-image-dataset).

| Category | Test Images | Correct Under Both Classification Methods |
|---|---:|---:|
| Fire | 100 | 99 (99%) |
| Non-fire | 100 | 86 (86%) |
| **Total** | **200** | **185 (92.5%)** |

Both classification methods (STRONG only and STRONG or UNCERTAIN) agreed with the ground truth on 92.5% of the images. This is image-level joint correctness from the Stages 6–8 experiment, prior to Stage 5 integration, not a measure of pixel-level localization accuracy or flight performance.

## Repository Organization

```text
Pentacube-capstone-Wildfire-imaging-payload/
├── CM4_Integrated_Imaging_Pipeline/
│   ├── src/
│   ├── models/
│   ├── requirements.txt
│   ├── README.md
│   ├── .gitignore
│   └── .gitattributes
└── README.md
```

See the [CM4 Integrated Imaging Pipeline documentation](./CM4_Integrated_Imaging_Pipeline/README.md) for installation instructions, software architecture, model configuration, execution commands, and communication details.

## Project Status

The integrated CM4 imaging subsystem has been implemented and demonstrated on the target hardware. Functional testing includes image acquisition, onboard processing, compression, and communication with the STM32. Further validation is required to establish wildfire localization accuracy under representative high-altitude imaging conditions.

---

Developed as part of the University of Virginia Electrical and Computer Engineering Capstone Program, 2026–2027.
