import cv2
import numpy as np
import glob
from scipy.optimize import least_squares

# ==========================================================
# CONFIGURATION
# ==========================================================

IMAGE_PATH = "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/calibration/input/11/*.jpg"

CHECKERBOARD = (8, 6)
SQUARE_SIZE = 24.0  # mm


# ==========================================================
# STEP 1: GENERATE OBJECT POINTS
# ==========================================================

def generate_object_points():

    objp = np.zeros(
        (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
        dtype=np.float64
    )

    objp[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE

    return objp


# ==========================================================
# STEP 2: DETECT CHECKERBOARD CORNERS
# ==========================================================

def detect_corners():

    object_points = []
    image_points = []
    image_size = None

    objp = generate_object_points()

    images = sorted(glob.glob(IMAGE_PATH))

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    for filename in images:

        img = cv2.imread(filename)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        current_size = gray.shape[::-1]

        if image_size is None:
            image_size = current_size

        if current_size != image_size:
            raise ValueError("Image resolution mismatch")

        ret, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD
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

            image_points.append(
                corners.reshape(-1, 2).astype(np.float64)
            )

            print("Detected:", filename)

        else:

            print("Not detected:", filename)

    if len(image_points) < 3:

        raise RuntimeError(
            "At least 3 suitable checkerboard images required"
        )

    return object_points, image_points, image_size


# ==========================================================
# STEP 3: CALCULATE HOMOGRAPHY FOR EACH IMAGE
# ==========================================================

def calculate_homographies(
    object_points,
    image_points,
    image_size
):

    width, height = image_size

    scale = max(width, height)

    # Image coordinate normalization matrix

    T = np.array([
        [1 / scale, 0, -width / (2 * scale)],
        [0, 1 / scale, -height / (2 * scale)],
        [0, 0, 1]
    ], dtype=np.float64)

    homographies = []

    for objp, imgp in zip(
        object_points,
        image_points
    ):

        imgp = imgp.reshape(-1, 2)

        imgp_h = np.column_stack([
            imgp,
            np.ones(len(imgp))
        ])

        normalized_points = (
            T @ imgp_h.T
        ).T[:, :2]

        H, _ = cv2.findHomography(
            objp[:, :2],
            normalized_points,
            method=0
        )

        if H is None:
            raise RuntimeError(
                "Homography estimation failed"
            )

        H = H / np.linalg.norm(H[:, :2])

        homographies.append(H)

    return homographies, T


# ==========================================================
# STEP 4: CONSTRUCT ROTATION CONSTRAINTS
# ==========================================================

def calculate_v(H, i, j):

    return np.array([

        H[0, i] * H[0, j],

        H[0, i] * H[1, j] +
        H[1, i] * H[0, j],

        H[1, i] * H[1, j],

        H[2, i] * H[0, j] +
        H[0, i] * H[2, j],

        H[2, i] * H[1, j] +
        H[1, i] * H[2, j],

        H[2, i] * H[2, j]

    ])


def construct_V(homographies):

    V = []

    for H in homographies:

        v12 = calculate_v(H, 0, 1)
        v11 = calculate_v(H, 0, 0)
        v22 = calculate_v(H, 1, 1)

        V.append(v12)
        V.append(v11 - v22)

    return np.asarray(V)


# ==========================================================
# STEP 5: SOLVE Vb = 0 USING SVD
# ==========================================================

def calculate_B(V):

    # Assume zero skew: B12 = 0

    V_reduced = V[:, [0, 2, 3, 4, 5]]

    # Normalize constraint equations

    norms = np.linalg.norm(
        V_reduced,
        axis=1,
        keepdims=True
    )

    V_reduced = V_reduced / np.maximum(
        norms, 1e-12
    )

    U, S, Vt = np.linalg.svd(V_reduced)

    print("\nSingular values:", S)

    print(
        "Null-space separation:",
        S[-2] / max(S[-1], 1e-15)
    )

    b = Vt[-1]

    B11, B22, B13, B23, B33 = b

    B = np.array([
        [B11, 0, B13],
        [0, B22, B23],
        [B13, B23, B33]
    ])

    return B


# ==========================================================
# STEP 6: CALCULATE CAMERA INTRINSIC MATRIX
# ==========================================================

def calculate_intrinsic(B):

    # Resolve arbitrary sign of homogeneous solution
    if B[0, 0] < 0:
        B = -B

    if np.any(np.linalg.eigvalsh(B) <= 0):
        raise RuntimeError(
            "Invalid B matrix. Check image orientations "
            "and initial homography estimation."
        )

    B11 = B[0, 0]
    B12 = B[0, 1]
    B13 = B[0, 2]

    B22 = B[1, 1]
    B23 = B[1, 2]
    B33 = B[2, 2]

    denominator = B11 * B22 - B12**2

    cy = (
        B12 * B13 - B11 * B23
    ) / denominator

    lam = B33 - (
        B13**2 +
        cy * (B12 * B13 - B11 * B23)
    ) / B11

    fx_squared = lam / B11

    fy_squared = (
        lam * B11 / denominator
    )

    if fx_squared <= 0 or fy_squared <= 0:
        raise RuntimeError("Invalid focal length")

    fx = np.sqrt(fx_squared)
    fy = np.sqrt(fy_squared)

    skew = -B12 * fx**2 * fy / lam

    cx = (
        skew * cy / fy -
        B13 * fx**2 / lam
    )

    K = np.array([
        [fx, skew, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    return K


# ==========================================================
# STEP 7: CALCULATE EXTRINSIC PARAMETERS
# ==========================================================

def calculate_extrinsics(K, homographies):

    rvecs = []
    tvecs = []

    K_inv = np.linalg.inv(K)

    for H in homographies:

        h1 = H[:, 0]
        h2 = H[:, 1]
        h3 = H[:, 2]

        r1 = K_inv @ h1
        r2 = K_inv @ h2
        t = K_inv @ h3

        lam = 2.0 / (
            np.linalg.norm(r1) +
            np.linalg.norm(r2)
        )

        # Ensure positive target depth
        if t[2] < 0:
            lam = -lam

        r1 *= lam
        r2 *= lam
        t *= lam

        r3 = np.cross(r1, r2)

        R = np.column_stack([r1, r2, r3])

        # Enforce valid rotation matrix
        U, _, Vt = np.linalg.svd(R)

        R = U @ Vt

        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt

        rvec, _ = cv2.Rodrigues(R)

        rvecs.append(rvec.reshape(3))
        tvecs.append(t.reshape(3))

    return rvecs, tvecs


# ==========================================================
# STEP 8: CAMERA PROJECTION FUNCTION
# ==========================================================

def project_points(objp, K, D, rvec, tvec):

    R, _ = cv2.Rodrigues(rvec)

    # World coordinates to camera coordinates

    camera_points = (
        R @ objp.T
    ).T + tvec.reshape(1, 3)

    X = camera_points[:, 0]
    Y = camera_points[:, 1]
    Z = camera_points[:, 2]

    # Normalized camera coordinates

    x = X / Z
    y = Y / Z

    # Radial distortion

    k1, k2 = D

    r2 = x**2 + y**2
    r4 = r2**2

    radial = 1 + k1 * r2 + k2 * r4

    xd = x * radial
    yd = y * radial

    # Convert normalized coordinates to pixels

    fx = K[0, 0]
    fy = K[1, 1]

    cx = K[0, 2]
    cy = K[1, 2]

    skew = K[0, 1]

    u = fx * xd + skew * yd + cx
    v = fy * yd + cy

    return np.column_stack([u, v])


# ==========================================================
# STEP 9: ESTIMATE RADIAL DISTORTION
# ==========================================================

def calculate_distortion(
    K,
    object_points,
    image_points,
    rvecs,
    tvecs
):

    L = []
    d = []

    fx = K[0, 0]
    fy = K[1, 1]

    cx = K[0, 2]
    cy = K[1, 2]

    skew = K[0, 1]

    for objp, imgp, rvec, tvec in zip(
        object_points,
        image_points,
        rvecs,
        tvecs
    ):

        R, _ = cv2.Rodrigues(rvec)

        camera_points = (
            R @ objp.T
        ).T + tvec.reshape(1, 3)

        x = camera_points[:, 0] / camera_points[:, 2]
        y = camera_points[:, 1] / camera_points[:, 2]

        r2 = x**2 + y**2
        r4 = r2**2

        u = fx * x + skew * y + cx
        v = fy * y + cy

        for j in range(len(objp)):

            L.append([
                (u[j] - cx) * r2[j],
                (u[j] - cx) * r4[j]
            ])

            L.append([
                (v[j] - cy) * r2[j],
                (v[j] - cy) * r4[j]
            ])

            d.append(imgp[j, 0] - u[j])
            d.append(imgp[j, 1] - v[j])

    L = np.asarray(L)
    d = np.asarray(d)

    D, _, _, _ = np.linalg.lstsq(
        L,
        d,
        rcond=None
    )

    return D


# ==========================================================
# STEP 10: REPROJECTION RESIDUALS
# ==========================================================

def residuals(params, object_points, image_points):

    # Log parameterization keeps focal lengths positive

    log_fx, log_fy, cx, cy, skew = params[:5]

    fx = np.exp(log_fx)
    fy = np.exp(log_fy)

    k1, k2 = params[5:7]

    K = np.array([
        [fx, skew, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    D = np.array([k1, k2])

    errors = []

    for i, (objp, imgp) in enumerate(
        zip(object_points, image_points)
    ):

        start = 7 + i * 6

        rvec = params[start:start + 3]
        tvec = params[start + 3:start + 6]

        projected = project_points(
            objp,
            K,
            D,
            rvec,
            tvec
        )

        error = imgp - projected

        errors.extend(error.ravel())

    return np.asarray(errors)


# ==========================================================
# STEP 11: NONLINEAR OPTIMIZATION
# LEVENBERG-MARQUARDT
# ==========================================================

def optimize_parameters(
    K,
    D,
    rvecs,
    tvecs,
    object_points,
    image_points
):

    initial_params = [

        np.log(K[0, 0]),
        np.log(K[1, 1]),

        K[0, 2],
        K[1, 2],
        K[0, 1],

        D[0],
        D[1]
    ]

    for rvec, tvec in zip(rvecs, tvecs):

        initial_params.extend(rvec)
        initial_params.extend(tvec)

    initial_params = np.asarray(initial_params)

    result = least_squares(
        residuals,
        initial_params,
        args=(object_points, image_points),
        method="lm",
        x_scale="jac",
        max_nfev=2000
    )

    print("Optimization success:", result.success)
    print("Optimization message:", result.message)
    print("Function evaluations:", result.nfev)
    print("Final cost:", result.cost)
    print("Optimality:", result.optimality)

    if not result.success:
        raise RuntimeError(
            "Calibration optimization failed: "
            + result.message
        )
    print("\nOptimization success:", result.success)
    print("Optimization message:", result.message)

    params = result.x

    log_fx, log_fy, cx, cy, skew = params[:5]

    fx = np.exp(log_fx)
    fy = np.exp(log_fy)

    K_final = np.array([
        [fx, skew, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    D_final = params[5:7]

    rvecs_final = []
    tvecs_final = []

    for i in range(len(object_points)):

        start = 7 + i * 6

        rvec = params[start:start + 3]
        tvec = params[start + 3:start + 6]

        rvecs_final.append(rvec)
        tvecs_final.append(tvec)

    return (
        K_final,
        D_final,
        rvecs_final,
        tvecs_final
    )


# ==========================================================
# STEP 12: CALCULATE RMS REPROJECTION ERROR
# ==========================================================

def calculate_rms(
    K,
    D,
    rvecs,
    tvecs,
    object_points,
    image_points
):

    total_error = 0
    total_points = 0

    for i, (objp, imgp, rvec, tvec) in enumerate(
        zip(
            object_points,
            image_points,
            rvecs,
            tvecs
        )
    ):

        projected = project_points(
            objp,
            K,
            D,
            rvec,
            tvec
        )

        error = imgp - projected

        squared_error = np.sum(error**2)

        image_rms = np.sqrt(
            squared_error / len(objp)
        )

        print(f"Image {i + 1} RMS: {image_rms:.4f}")

        total_error += squared_error
        total_points += len(objp)

    rms = np.sqrt(total_error / total_points)

    return rms


# ==========================================================
# MAIN CALIBRATION FUNCTION
# ==========================================================

def calibrate():

    object_points, image_points, image_size = (
        detect_corners()
    )

    print("\nNumber of valid images:", len(image_points))
    print("Image resolution:", image_size)

    # Calculate homographies

    H_normalized, T = calculate_homographies(
        object_points,
        image_points,
        image_size
    )

    # Construct rotation constraints

    V = construct_V(H_normalized)

    # Estimate B

    B = calculate_B(V)

    # Calculate normalized intrinsic matrix

    K_normalized = calculate_intrinsic(B)

    # Convert back to pixel coordinates

    T_inv = np.linalg.inv(T)

    K_initial = T_inv @ K_normalized

    K_initial /= K_initial[2, 2]

    print("\nNormalized Camera Matrix:")
    print(K_normalized)

    print("\nInitial Camera Matrix:")
    print(K_initial)

    # Convert homographies back to pixel coordinates

    homographies = [
        T_inv @ H
        for H in H_normalized
    ]

    # Calculate initial extrinsic parameters

    rvecs, tvecs = calculate_extrinsics(
        K_initial,
        homographies
    )

    # Calculate initial distortion

    D_initial = calculate_distortion(
        K_initial,
        object_points,
        image_points,
        rvecs,
        tvecs
    )

    print("\nInitial Distortion:\n", D_initial)

    print("\nInitial Reprojection Error:")

    rms_initial = calculate_rms(
        K_initial,
        D_initial,
        rvecs,
        tvecs,
        object_points,
        image_points
    )

    obj_cv = [
        p.astype(np.float32).reshape(-1, 1, 3)
        for p in object_points
    ]

    img_cv = [
        p.astype(np.float32).reshape(-1, 1, 2)
        for p in image_points
    ]

    K_cv = cv2.initCameraMatrix2D(
        obj_cv,
        img_cv,
        image_size,
        aspectRatio=0
    )

    print("\nManual Initial Camera Matrix:")
    print(K_initial)

    print("\nOpenCV Initial Camera Matrix:")
    print(K_cv)

    # Optimize all parameters

    K, D, rvecs, tvecs = optimize_parameters(
        K_initial,
        D_initial,
        rvecs,
        tvecs,
        object_points,
        image_points
    )

    print("\nFinal Reprojection Error:")

    rms_final = calculate_rms(
        K,
        D,
        rvecs,
        tvecs,
        object_points,
        image_points
    )

    print("\n========== FINAL RESULTS ==========")

    print("\nInitial Camera Matrix:\n", K_initial)
    print("\nFinal Camera Matrix:\n", K)

    print("\nInitial Distortion:", D_initial)
    print("\nFinal Distortion:", D)

    print("\nInitial RMS:", rms_initial)
    print("Final RMS:", rms_final)

    print("\nFirst Image Rotation Vector:\n", rvecs[0])
    print("\nFirst Image Translation Vector:\n", tvecs[0])

    np.savez(
        "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/calibration/input/zhang_calibration.npz",
        K=K,
        D=D,
        rvecs=np.asarray(rvecs),
        tvecs=np.asarray(tvecs),
        rms=rms_final,
        image_size=image_size
    )

    return K, D, rvecs, tvecs


if __name__ == "__main__":

    K, D, rvecs, tvecs = calibrate()