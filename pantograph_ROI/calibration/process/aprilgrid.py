import cv2
import numpy as np
from pathlib import Path

TAG_ROWS = 5
TAG_COLS = 8

TAG_SIZE = 23       # mm
TAG_GAP = 5.8        # mm

FIRST_TAG_ID = 0

TAG_FAMILY = cv2.aruco.DICT_APRILTAG_16h5


def generate_world_points():

    world_points = {}

    pitch = TAG_SIZE + TAG_GAP

    for row in range(TAG_ROWS):

        for col in range(TAG_COLS):

            tag_id = FIRST_TAG_ID + row * TAG_COLS + col

            x = col * pitch
            y = row * pitch

            corners = np.array([
                [x,            y,            0],
                [x + TAG_SIZE, y,            0],
                [x + TAG_SIZE, y + TAG_SIZE, 0],
                [x,            y + TAG_SIZE, 0]
            ], dtype=np.float32)

            world_points[tag_id] = corners

    return world_points

# def create_detector():

#     dictionary = cv2.aruco.getPredefinedDictionary(
#         TAG_FAMILY
#     )

#     parameters = cv2.aruco.DetectorParameters()

#     # Adaptive thresholding
#     parameters.adaptiveThreshWinSizeMin = 3
#     parameters.adaptiveThreshWinSizeMax = 53
#     parameters.adaptiveThreshWinSizeStep = 4
#     parameters.adaptiveThreshConstant = 7

#     # Allow smaller markers
#     parameters.minMarkerPerimeterRate = 0.01
#     parameters.maxMarkerPerimeterRate = 4.0

#     # Polygon approximation
#     parameters.polygonalApproxAccuracyRate = 0.05

#     # Distance from image boundary
#     parameters.minDistanceToBorder = 3

#     # Subpixel refinement
#     parameters.cornerRefinementMethod = (
#         cv2.aruco.CORNER_REFINE_SUBPIX
#     )

#     parameters.cornerRefinementWinSize = 5
#     parameters.cornerRefinementMaxIterations = 50
#     parameters.cornerRefinementMinAccuracy = 0.01

#     detector = cv2.aruco.ArucoDetector(
#         dictionary,
#         parameters
#     )

#     return detector

def create_detector():

    dictionary = cv2.aruco.getPredefinedDictionary(
        TAG_FAMILY
    )

    parameters = cv2.aruco.DetectorParameters()

    parameters.cornerRefinementMethod = (
        cv2.aruco.CORNER_REFINE_APRILTAG
    )

    parameters.aprilTagQuadDecimate = 1.0
    parameters.aprilTagQuadSigma = 0.0

    detector = cv2.aruco.ArucoDetector(
        dictionary,
        parameters
    )

    return detector

def detect_apriltags(gray, detector):

    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is None:
        return [], None, rejected

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001
    )

    refined_corners = []

    for corner in corners:

        pts = np.asarray(
            corner, dtype=np.float32
        ).reshape(-1, 1, 2).copy()

        refined = cv2.cornerSubPix(
            gray,
            pts,
            (5, 5),
            (-1, -1),
            criteria
        )

        refined_corners.append(
            refined.reshape(1, 4, 2)
        )

    return refined_corners, ids.flatten(), rejected

def get_corresponding_points(
    corners, ids, world_points
):

    object_points = []
    image_points = []

    if ids is None:
        return None, None

    # Sort detected tags by ID
    sorted_indices = np.argsort(ids)

    for i in sorted_indices:

        tag_id = int(ids[i])

        if tag_id not in world_points:
            continue

        # Detected 2D image coordinates
        points_2d = corners[i].reshape(4, 2)

        # Known 3D world coordinates
        points_3d = world_points[tag_id]

        image_points.extend(points_2d)
        object_points.extend(points_3d)

    object_points = np.asarray(
        object_points, dtype=np.float32
    ).reshape(-1, 3)

    image_points = np.asarray(
        image_points, dtype=np.float32
    ).reshape(-1, 2)

    return object_points, image_points

def get_corresponding_points(
    corners, ids, world_points
):

    object_points = []
    image_points = []

    if ids is None:
        return None, None

    # Sort detected tags by ID
    sorted_indices = np.argsort(ids)

    for i in sorted_indices:

        tag_id = int(ids[i])

        if tag_id not in world_points:
            continue

        # Detected 2D image coordinates
        points_2d = corners[i].reshape(4, 2)

        # Known 3D world coordinates
        points_3d = world_points[tag_id]

        image_points.extend(points_2d)
        object_points.extend(points_3d)

    object_points = np.asarray(
        object_points, dtype=np.float32
    ).reshape(-1, 3)

    image_points = np.asarray(
        image_points, dtype=np.float32
    ).reshape(-1, 2)

    return object_points, image_points

def calibrate():

    root = Path(__file__).resolve().parents[1]

    input_path = root / "input" / "april"

    output_path = root / "aprilgrid_output1"

    output_path.mkdir(parents=True, exist_ok=True)

    images = sorted([
        p for p in input_path.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]
    ])

    world_points = generate_world_points()

    detector = create_detector()

    objpoints = []
    imgpoints = []

    used_images = []

    image_size = None

    for image_path in images:

        img = cv2.imread(str(image_path))

        if img is None:
            continue

        gray = cv2.cvtColor(
            img, cv2.COLOR_BGR2GRAY
        )

        h, w = gray.shape

        if image_size is None:
            image_size = (w, h)

        if image_size != (w, h):
            print("Resolution mismatch:", image_path.name)
            continue

        # Detect AprilTags
        corners, ids,rejected = detect_apriltags(
            gray, detector
        )

        if ids is None:
            print("No tags:", image_path.name)
            continue

        # Match 2D and 3D points
        obj_pts, img_pts = get_corresponding_points(
            corners, ids, world_points
        )

        # Minimum 6 valid tags for this example
        if len(obj_pts) < 24:
            print("Insufficient tags:", image_path.name)
            continue

        objpoints.append(obj_pts)
        imgpoints.append(img_pts)

        used_images.append(image_path)

        # Draw detected AprilTags
        detected_img = img.copy()

        cv2.aruco.drawDetectedMarkers(
            detected_img,
            corners,
            ids.reshape(-1, 1)
        )

        cv2.imwrite(
            str(output_path / f"detected_{image_path.name}"),
            detected_img
        )

        print(
            image_path.name,
            "Valid tags:", len(obj_pts) // 4,
            "Corners:", len(img_pts)
        )

    if len(objpoints) < 3:
        print("Insufficient calibration images")
        return

    # Calculate camera parameters
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )

    print("\nCalibration results")

    print("\nRMS reprojection error:", rms)

    print("\nCamera matrix:\n", K)

    print("\nDistortion coefficients:\n", D)

    np.savez(
        output_path / "camera_calibration.npz",
        K=K,
        D=D,
        rvecs=np.asarray(rvecs),
        tvecs=np.asarray(tvecs),
        rms=rms,
        image_size=image_size
    )

    evaluate_calibration(
        objpoints,
        imgpoints,
        K,
        D,
        rvecs,
        tvecs,
        used_images,
        output_path
    )

def evaluate_calibration(
    objpoints,
    imgpoints,
    K,
    D,
    rvecs,
    tvecs,
    used_images,
    output_path
):

    total_squared_error = 0
    total_points = 0

    for i in range(len(objpoints)):

        img = cv2.imread(str(used_images[i]))

        if img is None:
            continue

        # Project 3D points into the corresponding image
        projected_points, _ = cv2.projectPoints(
            objpoints[i],
            rvecs[i],
            tvecs[i],
            K,
            D
        )

        projected_points = projected_points.reshape(-1, 2)

        detected_points = imgpoints[i].reshape(-1, 2)

        # Calculate residuals
        residuals = detected_points - projected_points

        errors = np.linalg.norm(
            residuals, axis=1
        )

        mean_error = np.mean(errors)

        rms_error = np.sqrt(np.mean(errors ** 2))

        total_squared_error += np.sum(errors ** 2)

        total_points += len(errors)

        print("\nImage:", used_images[i].name)
        print("Mean error:", mean_error)
        print("RMS error:", rms_error)

        # Draw detected points - Green
        for x, y in detected_points:

            cv2.circle(
                img,
                (round(float(x)), round(float(y))),
                5,
                (0, 255, 0),
                2
            )

        # Draw projected points - Red
        for x, y in projected_points:

            cv2.drawMarker(
                img,
                (round(float(x)), round(float(y))),
                (0, 0, 255),
                cv2.MARKER_CROSS,
                12,
                2
            )

        cv2.imwrite(
            str(
                output_path /
                f"projected_{used_images[i].name}"
            ),
            img
        )

    if total_points > 0:

        overall_rms = np.sqrt(
            total_squared_error / total_points
        )

        print("\nOverall RMS:", overall_rms)

if __name__ == "__main__":
    calibrate()