import numpy as np


def stage8_fusion(segmentation):
    regions = segmentation["regions"]
    labels = segmentation["labels"]

    image_h, image_w = labels.shape

    strong_mask = np.zeros(
        (image_h, image_w),
        dtype=np.uint8,
    )

    uncertain_mask = np.zeros(
        (image_h, image_w),
        dtype=np.uint8,
    )

    for region in regions:
        checks = {
            "red_chrominance": (
                region["mean_Cr"] >= 160
            ),
            "brightness": (
                region["p90_V"] >= 190
            ),
            "saturation": (
                region["mean_S"] >= 120
            ),
            "bright_core": (
                region["bright_core_fraction"] >= 0.015
            ),
            "texture": (
                region["mean_texture"] >= 13
            ),
            "local_contrast": (
                region["local_contrast"] >= 12
            ),
            "brightness_variation": (
                region["std_V"] >= 15
            ),
            "not_large_smooth_field": not (
                region["area_fraction"] >= 0.08
                and region["mean_texture"] < 18
            ),
        }

        failed_rules = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        strong = all(checks.values())

        uncertain = (
            not strong
            and checks["not_large_smooth_field"]
            and region["mean_Cr"] >= 155
            and region["p90_V"] >= 180
            and (
                checks["saturation"]
                or checks["local_contrast"]
            )
        )

        if strong:
            evidence = "STRONG"
        elif uncertain:
            evidence = "UNCERTAIN"
        else:
            evidence = "REJECTED"

        region["rule_checks"] = checks
        region["failed_rules"] = failed_rules
        region["evidence"] = evidence

        region_pixels = labels == region["id"]

        if evidence == "STRONG":
            strong_mask[region_pixels] = 255
        elif evidence == "UNCERTAIN":
            uncertain_mask[region_pixels] = 255

    segmentation["strong_mask"] = strong_mask
    segmentation["uncertain_mask"] = uncertain_mask

    return strong_mask, regions
