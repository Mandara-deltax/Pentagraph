### UNDISTORTION##

import cv2
import numpy as np

K = np.array([
    [2727.02968413 , 0, 1504.97940516],
    [0, 2727.38590867, 1997.10178999],
    [0, 0, 1]
], dtype=np.float64)

dist = np.array([
    0.12016954,
    -0.66785043,
    -0.00150022,
    0.00056755,
    1.79958594
], dtype=np.float64)

img = cv2.imread("/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/input/test/test.jpg")

if img is None:
    raise FileNotFoundError("Input image not found")

undistorted = cv2.undistort(img, K, dist)

cv2.imwrite("/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/input/undistorted1.jpg", undistorted)


#### (Metric 3D Distance Reconstruction Check #####

# import cv2
# import numpy as np
# from pathlib import Path

# Root= Path(__file__).parent
# # 1. Load the calibration matrices
# calib_path=Root/"calib_path"
# input=Root/"input"
# calib_data = np.load("calib_path/CalibrationMatrix.npz")
# mtx = calib_data["Camera_matrix"]
# dist = calib_data["distCoeff"]

# cols, rows = 8, 6
# square_size = 24.0

# objp = np.zeros((rows * cols, 3), np.float32)
# objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

# # Load a test image and find corners
# img = cv2.imread("input/test/test.jpg")
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

# if ret:
#     # Refine corners
#     criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
#     corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

#     # Find rvec and tvec using solvePnP
#     success, rvec, tvec = cv2.solvePnP(objp, corners_refined, mtx, dist)

#     if success:
#         # Project 3D points back to 2D using projectPoints
#         projected_points, _ = cv2.projectPoints(objp, rvec, tvec, mtx, dist)

#         # Calculate root-mean-square (RMS) error between detected and projected points
#         error = cv2.norm(corners_refined, projected_points, cv2.NORM_L2) / len(projected_points)
#         print(f"Reprojection Error: {error:.4f} pixels")
        
#         if error < 1.0:
#             print("Validation PASSED: Camera matrix is highly accurate!")
#         else:
#             print("Validation FAILED: Error is too high (> 1.0 pixel).")
# else:
#     print("Chessboard not found!")