# Custom ROI Using Detected AprilTags, `solvePnP()` and `projectPoints()`

## Overview

The goal of this part of the project is to dynamically update the Region of Interest (ROI) based on the position of AprilTags detected in each image.

The pipeline uses the detected AprilTag corners as 2D image points and establishes corresponding 3D object points. These point correspondences are used with OpenCV's `solvePnP()` to estimate the camera's extrinsic parameters (`rvec` and `tvec`). The resulting pose is then passed to `projectPoints()` to project the predefined 3D ROI points back into the image.

This allows the ROI to adapt to changes in the camera's position while maintaining a consistent relationship with the physical region of interest inside the vehicle.

---

## Input

The pipeline currently processes a set of **16 images**. Each image contains three AprilTags from the `tag16h5` family:

| Tag ID | Location |
| --- | --- |
| `0` | Center console box |
| `1` | Center back seat |
| `2` | Driver's seat |

Tag ID `0` is placed on the center console box, while Tag IDs `1` and `2` are placed on the center back seat and driver's seat, respectively.

The AprilTag detections are used to estimate the camera pose, which is subsequently used to determine the updated ROI.

---

## Camera Model

The input images are captured using a **double-sphere camera model**, rather than a conventional pinhole camera model.

Since the remainder of the processing pipeline uses OpenCV functionality such as `solvePnP()` and `projectPoints()`, the images must first be undistorted and represented using a compatible pinhole camera model.

The camera configuration therefore contains:

- The parameters required by the double-sphere camera model.
- The camera matrix for the equivalent pinhole camera.
- The distortion coefficients required by the OpenCV processing pipeline.

The raw images are first undistorted using `ds_msp`. The resulting images are then used for AprilTag detection and the remaining processing steps.

### Raw Image vs Undistorted Image

<details>
<summary>Raw vs Undistorted Image</summary>
<img src="docs/original_image.jpg" width="45%"> <img src="docs/undistorted_image.jpg" width="45%">
</details>

## Output

For every input image, the pipeline produces a corresponding output image with the dynamically calculated ROI overlaid on it.

In the current example, **16 input images produce 16 output images**.

The ROI is drawn using the BGR colour, `(0, 255, 255)`, which corresponds to yellow.

The ROI is calculated by projecting its predefined 3D points into the image using the camera pose estimated from the detected AprilTags.

### ROI Output

![alt text](docs/roi_14.jpg)

## Packages Used

- **`ds_msp`** — Used to undistort images captured using the double-sphere camera model.
- **`pupil_apriltags`** — Used to detect AprilTags.
- **`opencv`** — Used for camera pose estimation (`solvePnP()`), pose refinement, point projection (`projectPoints()`), reprojection-error calculation, and image processing.
- **`numpy`** — Used for array manipulation and numerical operations.

---

# Workflow

The complete pipeline consists of the following steps:

1. Configure the camera and AprilTags.
2. Pre-process and undistort the input images.
3. Detect the AprilTags.
4. Create the 3D object points for the detected AprilTags.
5. Estimate the camera pose using PnP.
6. Validate and, if necessary, refine the PnP result.
7. Project the 3D ROI into the image.
8. Fall back to the default ROI if a valid camera pose cannot be obtained.


## 1\. Configuration

The pipeline is controlled by two configuration files: one for the camera and one for the AprilTags and ROI.

### `camera_intrinsics`

The camera configuration contains the parameters required for both the original double-sphere camera model and the equivalent pinhole camera model.

The configuration includes:

- Dual-sphere camera parameters used for image undistortion.
- Pinhole camera intrinsic matrix.
- Focal lengths (`fx`, `fy`).
- Principal point (`cx`, `cy`).
- Distortion coefficients used by OpenCV.

### `april_tags`

The AprilTag configuration contains:

- AprilTag size.
- Annotation colours.
- ROI dimensions.
- Default 2D ROI coordinates.
- 3D ROI coordinates.
- ROI annotation colour.
- Other parameters required for dynamically updating the ROI.

## 2\. Pre-process the Images

The raw images are first pre-processed before AprilTag detection and pose estimation.

Images captured by the camera are stored in a flipped orientation. Additionally, because the images originate from a double-sphere camera, they contain distortion, particularly towards the edges of the image.

The images are therefore undistorted before being passed to the rest of the pipeline.

**Method:** `undistort_images()` from `utils/undistorter.py`

### Input

- List of paths to the images that need to be processed.

### Output

- List of paths to the corresponding undistorted images.

The undistorted images are stored in the `input` directory and are used as the input to the subsequent stages.

### Example

<details>
<summary>Original Image</summary>
<img src="docs/original_14.jpg" width="70%">
</details>

<details>
<summary>Undistorted Image</summary>
<img src="docs/undistorted_14.jpg" width="60%"> 
</details>


## 3\. Detect the AprilTags

AprilTags are detected in each undistorted image using `pupil_apriltags`.

Depending on the `should_flip` configuration, detection can be performed either directly on the image or on a horizontally flipped version of the image.

Only AprilTags satisfying **both** of the following conditions are considered valid:

- The tag belongs to the configured tag family.
- The tag ID is present in the configured set of valid tag IDs.

For every valid detection, the four tag corners are stored in a map using the tag ID as the key. All other detections are discarded.

If detection is performed on a flipped image, the detected corner coordinates are converted back to the coordinate system of the original image. This is done by transforming the x-coordinate using the image width.

**File:** `detector/pupil_detector.py`

### Input

- List of image paths.
- Camera intrinsics.
- AprilTag size in metres.
- AprilTag family.
- Set of valid AprilTag IDs.
- `should_flip` flag.
- Image width.

### Output

A mapping from image path to the detected AprilTag corners:

```
image_path
└── tag_id
        └── four corner coordinates
```

### Assumptions

- There is at most one AprilTag with a given ID in an image.
- The detected corners are returned in a consistent order.
- The AprilTag family and physical tag size are correctly configured.

### AprilTag Detection

<details>
<summary>Detected AprilTag Detections</summary>
<img src="docs/apriltag_detections_5.jpg" width="60%"> 
</details>

## 4\. Create the AprilTag 3D Object Points

The 3D object points used by `solvePnP()` are generated dynamically using the **first image in the sequence as the reference image**.

For each AprilTag detected in the reference image:

1. The four detected 2D image coordinates are obtained.
2. A depth value of `1` is assigned to each coordinate.
3. These coordinates are stored as the corresponding 3D object points.

The resulting object points are stored in `object_points`.

The same object points are then used throughout the entire pipeline.

### Important Considerations

This step is performed **only once** for a given sequence.

Only AprilTags detected in the reference image are included in the object-point set. Consequently, only those tags can subsequently be used for PnP estimation.

For example, if Tags `0` and `1` are detected in the reference image but Tag `2` is not, only Tags `0` and `1` will contribute corresponding object points during subsequent `solvePnP()` calls.

## 5\. Prepare the PnP Input

Before running the PnP solver, the detected AprilTag corners are matched with their corresponding 3D object points.

The `PnPInput` class is used to keep the following information together:

- Tag/corner labels.
- 2D image points.
- Corresponding 3D object points.

Only points for which both a detected image point and corresponding object point are available are included.

At least **four corresponding 2D–3D points** are required before attempting PnP. If fewer than four valid correspondences are available, the PnP step is skipped and the pipeline falls back to the default ROI.

---

## 6\. Estimate the Camera Pose Using PnP

The PnP solver estimates the camera's extrinsic parameters:

- `rvec` — Rotation vector describing the camera pose.
- `tvec` — Translation vector describing the camera pose.

Together, these parameters define the transformation between the 3D object coordinate system and the camera/image coordinate system.

### Reuse the Previous PnP Result

To avoid unnecessarily running PnP for every frame, the pipeline can reuse the previous successful PnP result.

If a previous result exists, the current AprilTag detections are compared against the previous detections. If the movement of the detected corners is below a configurable threshold, the previous `rvec` and `tvec` are reused.

This provides two benefits:

- Reduces the number of calls to `solvePnP()`.
- Avoids small frame-to-frame variations in the estimated ROI when the camera has not moved significantly.

If the detected corners have moved beyond the configured threshold, a new PnP solution is calculated.


## 7\. Run `solvePnP()`

OpenCV's `solvePnP()` is used to estimate the camera pose.

The default `cv2.SOLVEPNP_ITERATIVE` method requires at least six corresponding points in this pipeline. Therefore:

- If there are **six or more** image/object point correspondences, `cv2.SOLVEPNP_ITERATIVE` is used.
- If there are **four or five** correspondences, `cv2.SOLVEPNP_EPNP` is used.

The solver receives:

- 3D object points.
- 2D image points.
- Camera intrinsic matrix.
- Distortion coefficients.
- Selected PnP method.

If `solvePnP()` fails to produce a valid result, the pipeline falls back to the default ROI.

## 8\. Validate the PnP Result

A successful return value from `solvePnP()` does not necessarily guarantee that the estimated pose is reliable.

The resulting pose is therefore validated using **reprojection error**.

The estimated `rvec` and `tvec` are passed to `projectPoints()` together with:

- The 3D object points.
- Camera intrinsics.
- Distortion coefficients.

This produces the predicted 2D image locations of the AprilTag corners.

The predicted locations are compared against the originally detected image points.

### Reprojection Error

The difference between the detected and reprojected points is used to calculate a normalised reprojection error.

If the error is below the configured threshold, the PnP result is considered valid.

If the error is above the threshold, the initial pose is considered unreliable and the pipeline proceeds to pose refinement.

### PnP Refinement

The initial PnP result is refined using: `cv2.solvePnPRefineLM()`

The reprojection error is then calculated again using the refined `rvec` and `tvec`.

The result is accepted if the refined reprojection error is below the configured threshold.

If the refined result still exceeds the threshold, the PnP estimation is considered unsuccessful and the pipeline falls back to the default ROI.

### Reprojection Example


<details>
<summary>Reprojections</summary>
<img src="docs/reprojections_14.jpg" width="60%"> 
</details>

## 9\. Update the ROI

Once a valid PnP result is available, the predefined 3D ROI points are projected into the image using `projectPoints()`.

The process is:

```
AprilTag detections
    ↓
solvePnP()
    ↓
rvec / tvec
    ↓
projectPoints()
    ↓
2D ROI coordinates
    ↓
ROI drawing
```

The 3D ROI is therefore transformed into the current image coordinate system based on the estimated camera pose.

The projected ROI points are then processed to match the expected ROI dimensions and format before being drawn on the image.

The ROI is drawn using the configured ROI colour, which is currently:

### Dynamically Updated ROI

<details>
<summary>Output</summary>
<img src="docs/roi_14.jpg" width="60%"> 
</details>

## 10\. Fallback to the Default ROI

If a reliable PnP result cannot be obtained, the pipeline does not attempt to generate a new ROI.

Instead, it falls back to the predefined default ROI from the `april_tags` configuration.

The default ROI is used when:

- Fewer than four valid 2D–3D correspondences are available.
- `solvePnP()` fails.
- The initial PnP solution has an unacceptable reprojection error.
- The refined PnP solution also has an unacceptable reprojection error.
- No previous valid PnP result is available when one is required.

This ensures that the pipeline always produces an ROI, even when AprilTag detection or pose estimation temporarily fails.

---

# End-to-End Pipeline

The complete processing flow can be summarised as:

```
Raw Image
│
▼
Undistortion
│
▼
Undistorted Image
│
▼
AprilTag Detection
│
├── No sufficient detections ──► Default ROI
│
▼
2D AprilTag Corners
│
▼
Match with 3D Object Points
│
▼
Check Previous PnP Result
│
├── Movement below threshold ──► Reuse Previous Pose
│
▼
solvePnP()
│
▼
Reprojection Error
│
├── Error acceptable ──────────► Valid Pose
│
▼
solvePnPRefineLM()
│
▼
Reprojection Error
│
├── Error acceptable ──────────► Valid Pose
│
└── Error too high ────────────► Default ROI

Valid Pose
│
▼
projectPoints()
│
▼
Projected 2D ROI
│
▼
ROI Processing
│
▼
Output Image
```


