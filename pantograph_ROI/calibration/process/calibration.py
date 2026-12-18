from pathlib import Path
import cv2 
import numpy as np
import glob
import matplotlib.pyplot as plt
from openpyxl import Workbook

# corners of the square blocks (vertical and horizontal)
Root = Path(__file__).parent
calib_path=Root/"calibration"
input=Root/"calibration"
Ch_Dim = (8,6)
Sq_size = 24  #milimeters
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) 

obj_3D = np.zeros((Ch_Dim[0] * Ch_Dim[1], 3), np.float32)

obj_3D[:, :2] = (
    np.mgrid[0:Ch_Dim[0], 0:Ch_Dim[1]]
    .T.reshape(-1, 2)
    * Sq_size
)

# # print(obj_3D)

obj_points_3D = []  # 3d point in real world space
img_points_2D = []  # 2d points in image plane.


image_files = glob.glob("input/input/v2/*.jpg")
print(image_files)

for image in image_files:
    #print(image)
    
    img = cv2.imread(image)
    # image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

     
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, Ch_Dim, None)
    if ret == True:
        obj_points_3D.append(obj_3D.copy())
        corners2 = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)
        img_points_2D.append(corners2)

        img = cv2.drawChessboardCorners(gray, Ch_Dim, corners2, ret)

ret, mtx, dist_coeff, R_vecs, T_vecs = cv2.calibrateCamera(obj_points_3D, img_points_2D, gray.shape[::-1], None, None)
print("RMS Reprojection Error:", ret)
print("calibrated")

wb = Workbook()
ws = wb.active
ws.title = "Camera Calibration"

# Camera Matrix
ws.append(["Camera Matrix"])
for row in mtx:
    ws.append(row.tolist())

ws.append([])

# Distortion Coefficients
ws.append(["Distortion Coefficients"])
ws.append(["k1", "k2", "p1", "p2", "k3"])
ws.append(dist_coeff.flatten().tolist())

# Save Excel
calib_path.mkdir(parents=True, exist_ok=True)
excel_path = calib_path / "CalibrationResults_s25.xlsx"

wb.save(excel_path)

print("Excel saved at:", excel_path)

# -------------------------------------
# XY RESIDUAL ERROR SCATTER PLOT
# -------------------------------------

residual_x = []
residual_y = []

for i in range(len(obj_points_3D)):

    # Project 3D points using calibrated parameters
    projected_points, _ = cv2.projectPoints(
        obj_points_3D[i],
        R_vecs[i],
        T_vecs[i],
        mtx,
        dist_coeff
    )

    # Actual detected corners
    measured = img_points_2D[i].reshape(-1, 2)

    # Predicted corners
    predicted = projected_points.reshape(-1, 2)

    # Residual = predicted - measured
    residuals = predicted - measured

    residual_x.extend(residuals[:, 0])
    residual_y.extend(residuals[:, 1])


residual_x = np.array(residual_x)
residual_y = np.array(residual_y)

# Calculate statistics
mean_x = np.mean(residual_x)
mean_y = np.mean(residual_y)

std_x = np.std(residual_x)
std_y = np.std(residual_y)

rms = np.sqrt(
    np.mean(residual_x**2 + residual_y**2)
)

print("Mean X Residual:", mean_x)
print("Mean Y Residual:", mean_y)
print("Std X Residual:", std_x)
print("Std Y Residual:", std_y)
print("Total RMS Error:", rms)

# -------------------------------------
# Plot XY residuals
# -------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    residual_x,
    residual_y,
    s=8,
    alpha=0.5
)

# Zero reference lines
plt.axhline(0, color="red", linestyle="--")
plt.axvline(0, color="red", linestyle="--")

# Mark mean residual
plt.scatter(
    mean_x,
    mean_y,
    color="black",
    marker="x",
    s=100,
    label="Mean residual"
)

plt.xlabel("X Residual (pixels)")
plt.ylabel("Y Residual (pixels)")
plt.title("Camera Calibration - XY Residual Distribution")

plt.axis("equal")
plt.grid(True)
plt.legend()

plt.tight_layout()

# Save plot
calib_path.mkdir(parents=True, exist_ok=True)
plt.savefig(
    str(calib_path / "residual_scatter_1.png"),
    dpi=300
)

plt.show()


np.savez(
        "calib_path/calib_path/CalibrationMatrix_s25",
        Camera_matrix=mtx,
        distCoeff=dist_coeff,
        RotationalV=R_vecs,
        TranslationV=T_vecs,
    )