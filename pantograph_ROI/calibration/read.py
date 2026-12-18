import numpy as np
from pathlib import Path
import cv2

Root = Path(__file__).parent

calib_file = Root / "calib_path_v2" / "CalibrationMatrix_s25.npz"

data = np.load(calib_file)
np.set_printoptions(suppress=True, precision=8)

print("Available keys:", data.files)

print("\nCamera Matrix:")
print(data["Camera_matrix"])
# print(np.array2string(data["Camera_matrix"], precision=8, suppress_small=True))

print("\nDistortion Coefficients:")
print(data["distCoeff"])

# print("\nRotation Vectors:")
# print(data["RotationalV"])

# print("\nTranslation Vectors:")
# print(data["TranslationV"])


