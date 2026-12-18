from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PnPDebugData:
    # Image and projected points have shape (N, 2); object points have shape (N, 3).
    used_image_points: np.ndarray
    used_object_points: np.ndarray
    projected_image_points: np.ndarray
    # Global L2 projection residual divided by the number of correspondences.
    reprojection_error: float
    used_labels: list[str]


@dataclass(frozen=True)
class PnPResult:
    # Reuse and a successful new solve are distinct outcomes; both default to false.
    did_use_previous: bool = False
    was_pnp_successful: bool = False

    # Landmark baseline from a new solve, used for later motion comparisons.
    points: dict[str, list] | None = None

    rvec: cv2.typing.MatLike | None = None
    tvec: cv2.typing.MatLike | None = None

    # Debug information about reprojection, only set when in debug mode.
    debug_information: PnPDebugData | None = None
