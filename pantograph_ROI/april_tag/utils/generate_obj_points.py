import numpy as np
import cv2

def add_depth(input, depth_value: int = 1):
    # Exactly four (x, y) corners are expected; depth uses the reference coordinate units.
    return np.column_stack(
        [
            np.asarray(input).reshape(-1, 2),
            np.full(4, depth_value),
        ]
    )

def generate_tag_object_points(tag_size):

    half = tag_size / 2.0

    return np.array([
        [-half,  half, 0.0],  # TL
        [ half,  half, 0.0],  # TR
        [ half, -half, 0.0],  # BR
        [-half, -half, 0.0]   # BL
    ], dtype=np.float64)


def generate_roi_3d_from_reference(
    roi_2d,
    reference_rvec,
    reference_tvec,
    K,
    distortion_coeffs
):

    R, _ = cv2.Rodrigues(reference_rvec)

    t = np.asarray(
        reference_tvec,
        dtype=np.float64
    ).reshape(3, 1)

    # Camera position in AprilTag coordinates
    camera_center = -R.T @ t

    roi_3d = {}

    for name, corners in roi_2d.items():

        corners = np.asarray(
            corners,
            dtype=np.float64
        ).reshape(-1, 1, 2)

        # Convert pixel coordinates to normalized rays
        normalized = cv2.undistortPoints(
            corners,
            K,
            distortion_coeffs
        ).reshape(-1, 2)

        world_points = []

        for x, y in normalized:

            ray_camera = np.array([
                [x],
                [y],
                [1.0]
            ])

            # Convert ray into AprilTag coordinates
            ray_world = R.T @ ray_camera

            if abs(ray_world[2, 0]) < 1e-9:
                raise ValueError("Ray parallel to ROI plane")

            # Intersect ray with AprilTag plane Z = 0
            scale = (
                -camera_center[2, 0] /
                ray_world[2, 0]
            )

            if scale <= 0:
                raise ValueError("Intersection behind camera")

            point_3d = camera_center + scale * ray_world

            world_points.append(
                point_3d.flatten().tolist()
            )

        roi_3d[name] = world_points

    return roi_3d