# import cv2
# import numpy as np
# import sys
# from pathlib import Path
# import glob

# ROOT = Path(__file__).resolve().parents[1]
# sys.path.insert(0, str(ROOT))



# from detector import pupil_detector

# def get_homography_roi(
#     reference_tag_corners,
#     current_tag_corners,
#     reference_roi
# ):

#     reference_tag_corners = np.asarray(
#         reference_tag_corners,
#         dtype=np.float64
#     ).reshape(4, 2)

#     current_tag_corners = np.asarray(
#         current_tag_corners,
#         dtype=np.float64
#     ).reshape(4, 2)

#     reference_roi = np.asarray(
#         reference_roi,
#         dtype=np.float64
#     ).reshape(-1, 1, 2)

#     # Validate AprilTag corners
#     if len(reference_tag_corners) != 4:
#         return None

#     if len(current_tag_corners) != 4:
#         return None

#     # Calculate homography matrix
#     H, _ = cv2.findHomography(
#         reference_tag_corners,
#         current_tag_corners,
#         method=0
#     )

#     if H is None or not np.isfinite(H).all():
#         return None

#     # Transform reference ROI
#     projected_roi = cv2.perspectiveTransform(
#         reference_roi,
#         H
#     )

#     return projected_roi.reshape(-1, 2)


# output_dir="/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/april_tag/output/"

# frames = "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/april_tag/input/img/*.jpg"
# frames = sorted(glob.glob(
#     "/home/mandara/Documents/Git/Pentagraph/pentagraph_ROI/april_tag/input/img/*.jpg"
# ))

# # output_dir.mkdir(parents=True, exist_ok=True)
# reference_tag_corners = None
# reference_roi = None
# fx = 2727.02968
# fy = 2727.3859 
# # Optical Center
# cx =1504.979405
# cy = 1997.101789
# K= np.asarray(
#     [
#         [fx, 0.0, cx],
#         [0.0, fy, cy],
#         [0.0, 0.0, 1.0],
#     ]
# )
# april_tags_size=0.148
# tag_detector = pupil_detector.TagDetector(
#         tag_size=april_tags_size,
#         fx=K[0][0],
#         fy=K[1][1],
#         cx=K[0][2],
#         cy=K[1][2],
#     )

# for frame_idx, frame in enumerate(frames):
#     frame = cv2.imread(frame)
   
#     # Use your existing AprilTag detection function
#     current_tag_corners = tag_detector.detect_tags(frame,should_flip_image=True)
#     print("Detected tags:", current_tag_corners)
#     print("Dictionary keys:", current_tag_corners.keys())
#     if current_tag_corners is None:
#         continue

#     if frame_idx == 0:

#         # Store reference AprilTag corners
#         reference_tag_corners = np.array(
#             current_tag_corners
#         ).copy()

#         # Original ROI coordinates
#         reference_roi = np.array([
#             [1200, 950],
#             [2200, 950],
#             [2200, 1300],
#             [1200, 1300]
#         ], dtype=np.float64)

#     if reference_tag_corners is None:
#         continue

#     # Calculate updated ROI
#     projected_roi = get_homography_roi(
#         reference_tag_corners,
#         current_tag_corners,
#         reference_roi
#     )

#     if projected_roi is not None:

#         cv2.polylines(
#             frame,
#             [np.round(projected_roi).astype(np.int32)],
#             isClosed=True,
#             color=(255, 0, 255),
#             thickness=3
#         )

#     cv2.putText(
#         frame,
#         f"Frame: {frame_idx}",
#         (20, 40),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         1,
#         (255, 0, 255),
#         2
#     )

#     output_path = Path(output_dir)
#     output_path.mkdir(parents=True, exist_ok=True)

#     cv2.imwrite(
#         str(output_path / f"output_{frame_idx}.jpg"),
#         frame
#     )


import cv2
import numpy as np
import sys
from pathlib import Path
import glob

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import pupil_detector


def get_homography_roi(
    reference_tag_corners,
    current_tag_corners,
    reference_roi
):

    reference_tag_corners = np.asarray(
        reference_tag_corners,
        dtype=np.float64
    ).reshape(-1, 2)

    current_tag_corners = np.asarray(
        current_tag_corners,
        dtype=np.float64
    ).reshape(-1, 2)

    reference_roi = np.asarray(
        reference_roi,
        dtype=np.float64
    ).reshape(-1, 1, 2)

    # Validate AprilTag corners
    if reference_tag_corners.shape != (4, 2):
        return None

    if current_tag_corners.shape != (4, 2):
        return None

    # Calculate homography matrix
    H, _ = cv2.findHomography(
        reference_tag_corners,
        current_tag_corners,
        method=0
    )

    if H is None or not np.isfinite(H).all():
        return None

    # Transform reference ROI
    projected_roi = cv2.perspectiveTransform(
        reference_roi,
        H
    )

    return projected_roi.reshape(-1, 2)


# Input and output paths
output_dir = ROOT / "output" / "homography2"
output_dir.mkdir(parents=True, exist_ok=True)

frames = sorted(glob.glob(
    str(ROOT / "input/undistorted/*.jpg")
))

reference_tag_corners = None
reference_roi = None

# Camera intrinsic parameters
fx = 2727.02968
fy = 2727.3859

cx = 1504.979405
cy = 1997.101789

K = np.asarray([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0]
])

april_tags_size = 0.148
tag_id = 2

# Initialize AprilTag detector
tag_detector = pupil_detector.TagDetector(
    tag_size=april_tags_size,
    fx=K[0][0],
    fy=K[1][1],
    cx=K[0][2],
    cy=K[1][2],
)


for frame_idx, frame_path in enumerate(frames):

    frame = cv2.imread(frame_path)

    if frame is None:
        print("Failed to read:", frame_path)
        continue

    # Detect AprilTag
    detected_tags = tag_detector.detect_tags(
        frame,
        should_flip_image=True
    )

    # Check whether AprilTag ID 2 is detected
    if not detected_tags or tag_id not in detected_tags:

        print(f"Frame {frame_idx}: No AprilTag detected")

        if frame_idx == 0:
            print("Reference AprilTag not detected")
            break

        continue

    # Extract corner coordinates from dictionary
    current_tag_corners = np.asarray(
        detected_tags[tag_id],
        dtype=np.float64
    ).reshape(4, 2)

    print(f"\nFrame: {frame_idx}")
    print("Detected corners:", current_tag_corners)

    # Store reference frame information
    if frame_idx == 0:

        reference_tag_corners = (
            current_tag_corners.copy()
        )

        # Original ROI coordinates
        reference_roi = np.array([
            # [1387.82,759.21],
            # [2483.50,771.20],
            # [2458.70,1143.80],
            # [1386.90,1131.79],

            [1389.40,777.80],[2454.00,805.40],[2444.12,1157.24],[1387.95,1141.05]
            # [1194.20,1362.25],
            # [1934.17,1373.21],
            # [1895.57,2380.34],
            # [1196.56,2391.63]
            
        ], dtype=np.float64)

    if reference_tag_corners is None:
        continue

    # Calculate updated ROI
    projected_roi = get_homography_roi(
        reference_tag_corners,
        current_tag_corners,
        reference_roi
    )

    # Draw detected AprilTag corners
    for x, y in current_tag_corners:

        cv2.circle(
            frame,
            (int(round(x)), int(round(y))),
            8,
            (0, 255, 0),
            -1
        )

    # Draw projected ROI
    if projected_roi is not None:

        cv2.polylines(
            frame,
            [np.round(projected_roi).astype(np.int32)],
            isClosed=True,
            color=(255, 0, 255),
            thickness=3
        )

        print("Projected ROI:", projected_roi)

    # Display frame number
    cv2.putText(
        frame,
        f"Frame: {frame_idx}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 255),
        2
    )

    # Save output image
    cv2.imwrite(
        str(output_dir / f"output_{frame_idx}.jpg"),
        frame
    )