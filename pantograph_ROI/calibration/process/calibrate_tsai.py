import cv2
import numpy as np
import glob

from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


# ==========================================================
# CONFIGURATION
# ==========================================================

IMAGE_PATH = "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/calibration/input/s25/*.jpg"

CHECKERBOARD = (8, 6)
SQUARE_SIZE = 24.0  # mm


# ==========================================================
# STEP 1: GENERATE OBJECT POINTS
# ==========================================================

def generate_object_points():

    cols, rows = CHECKERBOARD

    objp = np.zeros(
        (cols * rows, 3),
        dtype=np.float64
    )
    

    objp[:, :2] = np.mgrid[
        0:cols, 0:rows
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE

    return objp


# ==========================================================
# STEP 2: DETECT CHECKERBOARD CORNERS
# ==========================================================

def detect_corners():

    object_points = []
    image_points = []
    filenames = []

    image_size = None

    objp = generate_object_points()

    images = sorted(glob.glob(IMAGE_PATH))

    for filename in images:

        image = cv2.imread(filename)

        if image is None:
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        current_size = gray.shape[::-1]

        if image_size is None:
            image_size = current_size

        if current_size != image_size:
            raise ValueError(
                "Image resolution mismatch"
            )

        ret, corners = cv2.findChessboardCornersSB(
            gray,
            CHECKERBOARD
        )

        if not ret:

            print("Not detected:", filename)
            continue

        object_points.append(objp.copy())

        image_points.append(
            corners.reshape(-1, 2).astype(np.float64)
        )

        filenames.append(filename)

        print("Detected:", filename)

    if len(image_points) == 0:
        raise RuntimeError(
            "No valid checkerboard images"
        )

    return (
        object_points,
        image_points,
        image_size,
        filenames
    )


# ==========================================================
# STEP 3: RADIAL ALIGNMENT CONSTRAINT
#
# yd * Xc - xd * Yc = 0
# ==========================================================

def estimate_rac(objp, imgp, cx, cy):

    X = objp[:, 0]
    Y = objp[:, 1]

    xd = imgp[:, 0] - cx
    yd = imgp[:, 1] - cy

    # Homogeneous linear equation:
    #
    # yd * (r11*X + r12*Y + tx)
    # -
    # xd * (r21*X + r22*Y + ty) = 0

    A = np.column_stack([

        yd * X,
        yd * Y,
        yd,

        -xd * X,
        -xd * Y,
        -xd
    ])

    norms = np.linalg.norm(A, axis=0)

    norms = np.maximum(norms, 1e-12)

    A_normalized = A / norms

    _, S, Vt = np.linalg.svd(
        A_normalized,
        full_matrices=False
    )

    if S[-2] < 1e-10:
        raise RuntimeError(
            "Degenerate RAC equations"
        )

    solution = Vt[-1] / norms

    return solution


# ==========================================================
# STEP 4: RECOVER ROTATION AND PARTIAL TRANSLATION
# ==========================================================

def recover_pose_candidates(solution):

    a, b, tx, c, d, ty = solution

    M = np.array([
        [a, b],
        [c, d]
    ])

    # For a valid rotation matrix, the largest
    # singular value of its upper-left 2x2 block
    # is one.

    U, S, Vt = np.linalg.svd(M)

    if S[0] < 1e-12:
        raise RuntimeError(
            "Invalid rotation initialization"
        )

    scale = 1.0 / S[0]

    candidates = []

    # Resolve global scale and tilt ambiguities

    for sign in [1.0, -1.0]:

        M_scaled = sign * scale * M

        tx_scaled = sign * scale * tx
        ty_scaled = sign * scale * ty

        U2, S2, Vt2 = np.linalg.svd(M_scaled)

        # Complete first two rotation columns
        # so that they are orthonormal.

        G = np.eye(2) - M_scaled.T @ M_scaled

        eigenvalues, eigenvectors = np.linalg.eigh(G)

        value = max(eigenvalues[-1], 0.0)

        z = np.sqrt(value) * eigenvectors[:, -1]

        for tilt_sign in [1.0, -1.0]:

            r1 = np.array([
                M_scaled[0, 0],
                M_scaled[1, 0],
                tilt_sign * z[0]
            ])

            r2 = np.array([
                M_scaled[0, 1],
                M_scaled[1, 1],
                tilt_sign * z[1]
            ])

            r3 = np.cross(r1, r2)

            R = np.column_stack([
                r1, r2, r3
            ])

            # Enforce valid rotation

            U3, _, Vt3 = np.linalg.svd(R)

            R = U3 @ Vt3

            if np.linalg.det(R) < 0:

                U3[:, -1] *= -1

                R = U3 @ Vt3

            candidates.append(
                (R, tx_scaled, ty_scaled)
            )

    return candidates


# ==========================================================
# STEP 5: ESTIMATE INITIAL FOCAL LENGTH AND tz
#
# xd = f * Xc / Zc
# yd = f * Yc / Zc
#
# Initially ignore radial distortion.
# ==========================================================

def estimate_focal_and_depth(
    objp,
    imgp,
    R,
    tx,
    ty,
    cx,
    cy
):

    rotated = (R @ objp.T).T

    Xc = rotated[:, 0] + tx
    Yc = rotated[:, 1] + ty

    Zr = rotated[:, 2]

    xd = imgp[:, 0] - cx
    yd = imgp[:, 1] - cy

    # f * Xc - xd * tz = xd * Zr
    # f * Yc - yd * tz = yd * Zr

    A = np.vstack([

        np.column_stack([
            Xc,
            -xd
        ]),

        np.column_stack([
            Yc,
            -yd
        ])
    ])

    B = np.concatenate([
        xd * Zr,
        yd * Zr
    ])

    norms = np.maximum(
        np.linalg.norm(A, axis=0),
        1e-12
    )

    A_normalized = A / norms

    solution, _, rank, _ = np.linalg.lstsq(
        A_normalized,
        B,
        rcond=None
    )

    if rank < 2:
        return None

    f, tz = solution / norms

    if not np.isfinite([f, tz]).all():
        return None

    if f <= 0 or np.any(Zr + tz <= 0):
        return None

    return f, tz


# ==========================================================
# STEP 6: INITIALIZE EACH IMAGE
# ==========================================================

def initialize_image(objp, imgp, cx, cy):

    solution = estimate_rac(
        objp,
        imgp,
        cx,
        cy
    )

    candidates = recover_pose_candidates(
        solution
    )

    best_error = np.inf
    best_result = None

    for R, tx, ty in candidates:

        result = estimate_focal_and_depth(
            objp,
            imgp,
            R,
            tx,
            ty,
            cx,
            cy
        )

        if result is None:
            continue

        f, tz = result

        tvec = np.array([
            tx, ty, tz
        ])

        camera_points = (
            R @ objp.T
        ).T + tvec

        x = camera_points[:, 0] / camera_points[:, 2]
        y = camera_points[:, 1] / camera_points[:, 2]

        projected = np.column_stack([

            f * x + cx,
            f * y + cy
        ])

        error = np.sqrt(
            np.mean(
                np.sum(
                    (imgp - projected)**2,
                    axis=1
                )
            )
        )

        if error < best_error:

            best_error = error

            rvec, _ = cv2.Rodrigues(R)

            best_result = (
                f,
                rvec.reshape(3),
                tvec,
                error
            )

    if best_result is None:

        raise RuntimeError(
            "No physically valid RAC solution. "
            "Check checkerboard inclination."
        )

    return best_result


# ==========================================================
# STEP 7: TSAI INVERSE RADIAL DISTORTION MODEL
#
# pu = pd * (1 + k1 * rd^2)
#
# Coordinates normalized by a fixed image scale.
# ==========================================================

def tsai_residuals(
    params,
    object_points,
    image_points,
    cx,
    cy,
    scale
):

    # Positive common focal length

    f = np.exp(params[0])

    k1 = params[1]

    residuals = []

    for i, (objp, imgp) in enumerate(
        zip(object_points, image_points)
    ):

        start = 2 + i * 6

        rvec = params[start:start + 3]
        tvec = params[start + 3:start + 6]

        R, _ = cv2.Rodrigues(rvec)

        camera_points = (
            R @ objp.T
        ).T + tvec

        Xc = camera_points[:, 0]
        Yc = camera_points[:, 1]
        Zc = camera_points[:, 2]

        # Ideal undistorted projected coordinates

        safe_Z = np.maximum(Zc, 1e-6)

        predicted = np.column_stack([

            f * Xc / safe_Z,
            f * Yc / safe_Z
        ])

        # Observed distorted coordinates

        distorted = imgp - np.array([
            cx, cy
        ])

        r2 = np.sum(
            (distorted / scale)**2,
            axis=1
        )

        corrected = distorted * (
            1 + k1 * r2[:, None]
        )

        error = corrected - predicted

        # Penalize points behind the camera

        depth_penalty = 100.0 * np.minimum(
            Zc - 1e-6,
            0.0
        )

        residuals.extend(error.ravel())
        residuals.extend(depth_penalty)

    return np.asarray(residuals)


# ==========================================================
# STEP 8: JACOBIAN SPARSITY
#
# Each image depends only on common intrinsics
# and its own extrinsic parameters.
# ==========================================================

def create_jacobian_sparsity(object_points):

    total_residuals = sum(
        3 * len(p) for p in object_points
    )

    total_params = 2 + 6 * len(object_points)

    J = lil_matrix(
        (total_residuals, total_params),
        dtype=int
    )

    row = 0

    for i, objp in enumerate(object_points):

        n = 3 * len(objp)

        start = 2 + 6 * i

        J[row:row + n, :2] = 1

        J[row:row + n, start:start + 6] = 1

        row += n

    return J.tocsr()


# ==========================================================
# STEP 9: NONLINEAR REFINEMENT
# ==========================================================

def optimize(
    initial_f,
    rvecs,
    tvecs,
    object_points,
    image_points,
    image_size
):

    width, height = image_size

    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    scale = float(max(width, height))

    initial_params = [
        np.log(initial_f),
        0.0
    ]

    for rvec, tvec in zip(rvecs, tvecs):

        initial_params.extend(rvec)
        initial_params.extend(tvec)

    initial_params = np.asarray(
        initial_params,
        dtype=np.float64
    )

    lower = np.full(
        len(initial_params),
        -np.inf
    )

    upper = np.full(
        len(initial_params),
        np.inf
    )

    # Broad computational focal-length bounds
    # expressed relative to image dimensions.

    lower[0] = np.log(0.01 * scale)
    upper[0] = np.log(100.0 * scale)

    # Require monotonic inverse radial distortion
    # across the full image.

    r_max_squared = (
        (cx / scale)**2 +
        (cy / scale)**2
    )

    lower[1] = -0.99 / (
        3.0 * r_max_squared
    )

    for i in range(len(tvecs)):

        tz_index = 2 + 6 * i + 5

        lower[tz_index] = 1e-6

    result = least_squares(

        tsai_residuals,

        initial_params,

        args=(
            object_points,
            image_points,
            cx,
            cy,
            scale
        ),

           method="trf",

        bounds=(lower, upper),

        tr_solver="exact",

        jac="2-point",

        x_scale="jac",

        max_nfev=5000,

        ftol=1e-6,
        xtol=1e-6,
        gtol=1e-6,

        verbose=2

    )


    print("Message:", result.message)

    print("\n========== OPTIMIZATION DEBUG ==========")

    print("Success:", result.success)
    print("Message:", result.message)
    print("Function evaluations:", result.nfev)
    print("Final cost:", result.cost)
    print("Optimality:", result.optimality)

    f_estimated = np.exp(result.x[0])
    k1_estimated = result.x[1]

    K_estimated = np.array([
        [f_estimated, 0, cx],
        [0, f_estimated, cy],
        [0, 0, 1]
    ])

    print("\nEstimated Camera Matrix:")
    print(K_estimated)

    print("\nEstimated distortion:", k1_estimated)

    print(
        "Estimated pixel-coordinate distortion:",
        k1_estimated / scale**2
    )

    print(
        "Actual corrected-space RMS:",
        np.sqrt(
            2 * result.cost /
            sum(len(p) for p in object_points)
        )
    )

    if not result.success:
        raise RuntimeError(
            "Calibration optimization failed"
        )
    f = np.exp(result.x[0])

    k1 = result.x[1]

    K = np.array([
        [f, 0, cx],
        [0, f, cy],
        [0, 0, 1]
    ])

    final_rvecs = []
    final_tvecs = []

    for i in range(len(object_points)):

        start = 2 + i * 6

        final_rvecs.append(
            result.x[start:start + 3]
        )

        final_tvecs.append(
            result.x[start + 3:start + 6]
        )

    return (
        K,
        k1,
        scale,
        final_rvecs,
        final_tvecs
    )


# ==========================================================
# STEP 10: CALCULATE CORRECTED-SPACE RMS ERROR
# ==========================================================

def calculate_rms(
    K,
    k1,
    scale,
    rvecs,
    tvecs,
    object_points,
    image_points
):

    total_error = 0.0
    total_points = 0

    f = K[0, 0]

    center = np.array([
        K[0, 2],
        K[1, 2]
    ])

    for i, (objp, imgp, rvec, tvec) in enumerate(
        zip(
            object_points,
            image_points,
            rvecs,
            tvecs
        )
    ):

        R, _ = cv2.Rodrigues(rvec)

        camera_points = (
            R @ objp.T
        ).T + tvec

        if np.any(camera_points[:, 2] <= 0):

            raise RuntimeError(
                "Invalid camera depth"
            )

        x = camera_points[:, 0] / camera_points[:, 2]

        y = camera_points[:, 1] / camera_points[:, 2]

        projected = np.column_stack([
            f * x,
            f * y
        ])

        distorted = imgp - center

        r2 = np.sum(
            (distorted / scale)**2,
            axis=1
        )

        corrected = distorted * (
            1 + k1 * r2[:, None]
        )

        error = corrected - projected

        squared_error = np.sum(error**2)

        rms = np.sqrt(
            squared_error / len(objp)
        )

        print(
            f"Image {i + 1} RMS: {rms:.4f}"
        )

        total_error += squared_error
        total_points += len(objp)

    return np.sqrt(
        total_error / total_points
    )


# ==========================================================
# MAIN CALIBRATION FUNCTION
# ==========================================================

def calibrate():

    (
        object_points,
        image_points,
        image_size,
        filenames

    ) = detect_corners()

    width, height = image_size

    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    print("\nImage size:", image_size)

    focal_lengths = []
    initial_rvecs = []
    initial_tvecs = []

    valid_object_points = []
    valid_image_points = []
    valid_filenames = []

    # Initialize each image using Tsai RAC

    for i, (objp, imgp) in enumerate(
        zip(object_points, image_points)
    ):

        try:

            f, rvec, tvec, error = initialize_image(
                objp,
                imgp,
                cx,
                cy
            )

        except RuntimeError as e:

            print(
                "Initialization failed:",
                filenames[i],
                e
            )

            continue

        focal_lengths.append(f)

        initial_rvecs.append(rvec)

        initial_tvecs.append(tvec)

        valid_object_points.append(objp)

        valid_image_points.append(imgp)

        valid_filenames.append(filenames[i])

        print(
            f"Image {i + 1}: "
            f"f = {f:.4f}, "
            f"RMS = {error:.4f}"
        )

    if len(focal_lengths) == 0:

        raise RuntimeError(
            "All RAC initializations failed"
        )

    # Robust common focal length initialization

    initial_f = np.median(focal_lengths)

    print("\nIndividual focal lengths:")

    print(np.asarray(focal_lengths))

    print("\nMedian focal length:", initial_f)

    print(
        "Number of initialized images:",
        len(focal_lengths)
    )

    K_initial = np.array([
        [initial_f, 0, cx],
        [0, initial_f, cy],
        [0, 0, 1]
    ])

    print("\nInitial Camera Matrix:")

    print(K_initial)

    # Refine each initial translation depth
    # for the common starting focal length.

    for i in range(len(initial_tvecs)):

        initial_tvecs[i][2] *= (
            initial_f / focal_lengths[i]
        )

    # Joint optimization

    (
        K,
        k1,
        scale,
        rvecs,
        tvecs

    ) = optimize(

        initial_f,

        initial_rvecs,

        initial_tvecs,

        valid_object_points,

        valid_image_points,

        image_size
    )

    rms = calculate_rms(

        K,
        k1,
        scale,

        rvecs,
        tvecs,

        valid_object_points,
        valid_image_points
    )

    # Final results

    print("\n========== FINAL RESULTS ==========")

    print("\nInitial Camera Matrix:")

    print(K_initial)

    print("\nFinal Camera Matrix:")

    print(K)

    print("\nTsai inverse distortion:", k1)

    print(
        "Pixel-coordinate distortion:",
        k1 / scale**2
    )

    print("\nCorrected-space RMS:", rms)

    print("\nFirst Image Rotation:")

    print(rvecs[0])

    print("\nFirst Image Translation:")

    print(tvecs[0])

    np.savez(

        "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/calibration/input/tsai_calibration.npz",

        K=K,

        k1=k1,

        distortion_scale=scale,

        rvecs=np.asarray(rvecs),

        tvecs=np.asarray(tvecs),

        rms=rms,

        filenames=np.asarray(valid_filenames)
    )

    return K, k1, rvecs, tvecs


if __name__ == "__main__":

    K, D, rvecs, tvecs = calibrate()