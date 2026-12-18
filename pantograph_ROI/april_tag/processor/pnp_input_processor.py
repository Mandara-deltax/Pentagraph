# Pair detected image corners with reference object points.

import numpy as np

from schemas.pnp_input import PnPInput

# Detected corners and configured object points must share this positional order.
CORNER_NAMES = ("TL", "TR", "BR", "BL")


def gather_pnp_input(
    detections: dict[str, list],
    obj_pts_config: dict,
):
    if detections is None:
        return None

    img_pts = []
    labels = []
    obj_pts = []

    for tag_id, corners in detections.items():
        # Tags absent from the reference cannot contribute 2D/3D correspondences.
        if tag_id not in obj_pts_config:
            continue

        for corner_name, corner in zip(CORNER_NAMES, corners):
            img_pts.append(corner)
            labels.append(f"{tag_id}_{corner_name}")

        obj_pts.extend(obj_pts_config[tag_id])

    # Matching rows describe the same landmark: image shape (N, 2), object shape (N, 3).
    return PnPInput(labels=labels, img_pts=np.array(img_pts), obj_pts=np.array(obj_pts))
