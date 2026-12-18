import cv2
import numpy as np
import glob
from scipy.optimize import least_squares
from pathlib import Path

Root= Path(__file__).parent.parent
# Checkerboard configuration
CHECKERBOARD = (8, 6)
SQUARE_SIZE = 24.0  # mm

input= Root/"input"
IMAGE_PATH = "input/cctv1/*.jpg"

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


# --------------------------------------------------
# STEP 1: Prepare 3D object points
# --------------------------------------------------

objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

object_points = []
image_points = []

images = sorted(glob.glob(IMAGE_PATH))
image_size = None

for fname in images:

    img = cv2.imread(fname)

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if image_size is None:
        image_size = gray.shape[::-1]

    if gray.shape[::-1] != image_size:
        raise ValueError("All images must have the same resolution")

    ret, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        None
    )

    if ret:

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        object_points.append(objp.copy())
        image_points.append(corners)

        print("Detected:", fname)

if len(object_points) < 3:
    raise ValueError("Insufficient checkerboard images")

print("Total valid images:", len(object_points))


# --------------------------------------------------
# STEP 2: OpenCV camera calibration
# --------------------------------------------------

rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
    object_points,
    image_points,
    image_size,
    None,
    None
)

print("\n========== OpenCV Calibration ==========")

print("\nInitial K:\n", K)
print("\nInitial D:\n", D)
print("\nInitial RMS:", rms)


# --------------------------------------------------
# STEP 3: Prepare initial parameters
# --------------------------------------------------

fx = K[0, 0]
fy = K[1, 1]
cx = K[0, 2]
cy = K[1, 2]

initial_intrinsics = np.array([
    fx, fy, cx, cy
])

initial_distortion = D.ravel()

initial_extrinsics = []

for rvec, tvec in zip(rvecs, tvecs):

    initial_extrinsics.extend(rvec.ravel())
    initial_extrinsics.extend(tvec.ravel())

initial_params = np.concatenate([
    initial_intrinsics,
    initial_distortion,
    initial_extrinsics
])

num_dist = len(initial_distortion)
num_images = len(object_points)


# --------------------------------------------------
# STEP 4: Unpack camera parameters
# --------------------------------------------------

def unpack_parameters(params):

    fx, fy, cx, cy = params[:4]

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)

    D = params[4:4 + num_dist]

    extrinsics = params[4 + num_dist:].reshape(
        num_images, 6
    )

    return K, D, extrinsics


# --------------------------------------------------
# STEP 5: Calculate reprojection residuals
# --------------------------------------------------

def residuals(params):

    K, D, extrinsics = unpack_parameters(params)

    all_errors = []

    for i in range(num_images):

        rvec = extrinsics[i, :3]
        tvec = extrinsics[i, 3:]

        projected_points, _ = cv2.projectPoints(
            object_points[i].astype(np.float64),
            rvec,
            tvec,
            K,
            D
        )

        detected_points = image_points[i].reshape(-1, 2)
        projected_points = projected_points.reshape(-1, 2)

        error = detected_points - projected_points

        all_errors.extend(error.ravel())

    return np.asarray(all_errors, dtype=np.float64)


# --------------------------------------------------
# STEP 6: Bundle Adjustment optimization
# --------------------------------------------------

print("\nStarting Bundle Adjustment...")

result = least_squares(
    residuals,
    initial_params,
    method="lm",
    x_scale="jac",
    ftol=1e-10,
    xtol=1e-10,
    gtol=1e-10,
    max_nfev=5000,
    verbose=2
)


# --------------------------------------------------
# STEP 7: Extract optimized parameters
# --------------------------------------------------

K_opt, D_opt, extrinsics_opt = unpack_parameters(
    result.x
)

rvecs_opt = extrinsics_opt[:, :3]
tvecs_opt = extrinsics_opt[:, 3:]


# --------------------------------------------------
# STEP 8: Calculate RMS reprojection error
# --------------------------------------------------

def calculate_rms(params):

    errors = residuals(params).reshape(-1, 2)

    rms = np.sqrt(
        np.mean(np.sum(errors ** 2, axis=1))
    )

    return rms


initial_rms = calculate_rms(initial_params)
final_rms = calculate_rms(result.x)


# --------------------------------------------------
# STEP 9: Display comparison
# --------------------------------------------------

print("\n========== Bundle Adjustment Results ==========")

print("\nInitial K:\n", K)
print("\nOptimized K:\n", K_opt)

print("\nInitial D:\n", D.ravel())
print("\nOptimized D:\n", D_opt)

print("\nInitial RMS:", initial_rms)
print("Final RMS:", final_rms)

print("\nDifference in K:\n", K_opt - K)
print("\nDifference in D:\n", D_opt - D.ravel())

print("\nOptimization successful:", result.success)
print("Optimization message:", result.message)


# --------------------------------------------------
# STEP 10: Save optimized calibration
# --------------------------------------------------

np.savez(
    "bundle_adjusted_calibration.npz",
    K=K_opt,
    D=D_opt,
    rvecs=rvecs_opt,
    tvecs=tvecs_opt,
    rms=final_rms
)

print("\nCalibration saved successfully.")