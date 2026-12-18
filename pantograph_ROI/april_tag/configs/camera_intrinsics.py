# Source double-sphere calibration and intrinsics for the undistorted images.

import numpy as np

# # Focal Point dsmsp
# fx = 2725.63
# fy = 2728.00
# # Optical Center
# cx =1496.95
# cy = 2024.59

# Focal Point opencv
fx = 2727.02968
fy = 2727.3859 
# Optical Center
cx =1504.979405
cy = 1997.101789

# fx = 1238.07648863
# fy = 1234.87799358
# # Optical Center
# cx =931.79570195
# cy =  443.0054876
# # Double-sphere model parameters: sphere shift and blending coefficient.
# xi = 0.1832123983078232
# alpha_ds = 0.8086092276895024

# Calibrated source-image dimensions in pixels.
width = 3000
height = 4000

K = np.asarray(
    [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]
)

# Pinhole intrinsics used when images are already undistorted.
# UNDISTORTED_K = np.asarray(
#     [[569.12473918, 0.0, 960.0], [0.0, 569.12473918, 540.0], [0.0, 0.0, 1.0]]
# # )

# DISTORTION_COEFFS =np.asarray(
#     [ 0.12016954, -0.66785043, -0.00150022,  0.00056755,  1.79958594]
# )
# DISTORTION_COEFFS =np.asarray(
#     [-0.63555679,  -8.41531809,  -0.09266566, -0.02163179, 167.13673678]
# )
DISTORTION_COEFFS = np.zeros(5)