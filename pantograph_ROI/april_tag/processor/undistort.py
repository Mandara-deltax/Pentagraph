import cv2
import numpy as np
from pathlib import Path
import glob

# Input and output directories
input_dir = Path(
    "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/april_tag/input/img"
)

output_dir = input_dir.parent / "undistorted"

output_dir.mkdir(parents=True, exist_ok=True)

# Camera intrinsic parameters
fx = 2727.02968
fy = 2727.3859
cx = 1504.979405
cy = 1997.101789

K = np.asarray([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

# Distortion coefficients: k1, k2, p1, p2, k3
# Replace with your actual calibrated distortion coefficients
D = np.array([ 0.12016954, -0.66785043, -0.00150022,  0.00056755,  1.79958594], dtype=np.float64)

# Read all images
frames = sorted(glob.glob(str(input_dir / "*.jpg")))

for frame_idx, frame_path in enumerate(frames):

    frame = cv2.imread(frame_path)

    if frame is None:
        print("Failed to read:", frame_path)
        continue

    # Undistort image
    undistorted_frame = cv2.undistort(
        frame,
        K,
        D,
        None,
        K
    )

    # Save with original filename
    output_path = output_dir / Path(frame_path).name

    cv2.imwrite(str(output_path), undistorted_frame)

    print(f"Saved: {output_path}")

print("Undistortion completed")