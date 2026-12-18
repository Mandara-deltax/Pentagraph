import numpy as np
import cv2

from schemas.pnp_output import PnPResult, PnPDebugData
from schemas.pnp_input import PnPInput

from utils import visualiser

def create_dict(labels: list[str], img_pts: list):
    # Stable labels allow comparison when detection order changes between frames.
    points_dict = {}
    for i, label in enumerate(labels):
        points_dict[label] = img_pts[i]

    return points_dict


def camera_likely_moved(
    current_points: dict[str, tuple],
    last_accepted_points: dict[str, tuple],
    pixel_threshold: float = 4.0,
    min_common_labels: int = 4,
) -> bool:
    common = set(current_points) & set(last_accepted_points)
    if len(common) < min_common_labels:
        return True

    displacements = [
        np.linalg.norm(np.array(current_points[l]) - np.array(last_accepted_points[l]))
        for l in common
    ]
    return np.median(displacements) > pixel_threshold


def calculate_reprojection_error(
    rvec,
    tvec,
    image_points,
    object_points,
    K,
    distortion_coeffs,
):
    projected_points, _ = cv2.projectPoints(
        object_points, rvec, tvec, K, distortion_coeffs
    )
    error = cv2.norm(
        image_points.astype(np.float64),
        projected_points.reshape(-1, 2).astype(np.float64),
        cv2.NORM_L2,
    ) / len(image_points)
    return projected_points, error


def pnp_solver(
    input: PnPInput,
    previous_result: PnPResult,
    K: np.ndarray,
    distortion_coeffs: np.array,
    enable_debug: bool = False,
) -> PnPResult:

    # With no observations there is no evidence that the camera stayed still.
    # The application therefore chooses its configured default ROI.
    if input.img_pts is None or len(input.img_pts) == 0:
        return PnPResult(was_pnp_successful=False)

    if len(input.labels) != len(input.img_pts):
        return PnPResult(was_pnp_successful=False)

    # Do not call camera_likely_moved with fewer than four usable landmarks.
    # Even if some match the previous frame, they cannot support a new PnP pose.
    if len(input.img_pts) < 4:
        return PnPResult(was_pnp_successful=False)

    # Reusing the previous pose suppresses ROI jitter while the detected static
    # interior landmarks remain within the configured displacement threshold.
    points_dict = create_dict(input.labels, input.img_pts)
    if previous_result and not camera_likely_moved(
        current_points=points_dict,
        last_accepted_points=previous_result.points,
    ):

        if enable_debug:
            projected_points, reprojection_error = (
                calculate_reprojection_error(
                    previous_result.rvec,
                    previous_result.tvec,
                    input.img_pts,       # current frame detections
                    input.obj_pts,
                    K,
                    distortion_coeffs,
                )
            )

            debug_data = PnPDebugData(
                used_labels=input.labels,
                used_image_points=input.img_pts,
                used_object_points=input.obj_pts,
                projected_image_points=projected_points.reshape(-1, 2),
                reprojection_error=reprojection_error,
            )


        return PnPResult(
            # rvec=previous_result.rvec,
            # tvec=previous_result.tvec,
            did_use_previous=True,
            was_pnp_successful=False,
            points=points_dict,
            rvec=previous_result.rvec,
            tvec=previous_result.tvec,
            debug_information=debug_data,
        )


    if len(input.img_pts) != len(input.obj_pts):
        return PnPResult(was_pnp_successful=False)

    # Use EPNP for four or five correspondences; use iterative estimation otherwise.
    pnp_flag = cv2.SOLVEPNP_ITERATIVE
    if len(input.img_pts) < 6:
        pnp_flag = cv2.SOLVEPNP_EPNP #cv2.SOLVEPNP_IPPE_SQUARE

    success, rvec, tvec = cv2.solvePnP(
        input.obj_pts,
        input.img_pts,
        K,
        distortion_coeffs,
        flags=pnp_flag,
    )

    if not success:
        return PnPResult(
            was_pnp_successful=False,
        )

    projected_points, projection_error = calculate_reprojection_error(
        rvec, tvec, input.img_pts, input.obj_pts, K, distortion_coeffs
    )

    final_rvec, final_tvec = rvec, tvec
    final_projected_points = projected_points
    final_error = projection_error

    # If the reprojection error is high, refine it using LM refinement
    was_pnp_successful = False
    if projection_error < 15.0:
        was_pnp_successful = True
    else:
        rvec_refine, tvec_refine = cv2.solvePnPRefineLM(
            input.obj_pts, input.img_pts, K, distortion_coeffs, rvec, tvec
        )

        refine_projected_points, refine_projection_error = calculate_reprojection_error(
            rvec_refine,
            tvec_refine,
            input.img_pts,
            input.obj_pts,
            K,
            distortion_coeffs,
        )

        if refine_projection_error >= 15.0:
            was_pnp_successful = False
        else:
            final_rvec, final_tvec = rvec_refine, tvec_refine
            final_projected_points = refine_projected_points
            final_error = refine_projection_error
            was_pnp_successful = True

    debug_data = None
    if enable_debug:
        debug_data = PnPDebugData(
            used_labels=input.labels,
            used_image_points=input.img_pts,
            used_object_points=input.obj_pts,
            projected_image_points=final_projected_points.reshape(-1, 2),
            reprojection_error=final_error,
        )

    return PnPResult(
        was_pnp_successful=was_pnp_successful,
        points=points_dict,
        rvec=final_rvec,
        tvec=final_tvec,
        debug_information=debug_data,
    )

def rvec_to_degrees(rvec):
        R, _ = cv2.Rodrigues(rvec)

        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0

        yaw = np.degrees(x)
        pitch = np.degrees(y)
        roll = np.degrees(z)

        return roll, pitch, yaw