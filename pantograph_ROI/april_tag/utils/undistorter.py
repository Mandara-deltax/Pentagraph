import cv2
import ds_msp
from pathlib import Path

import configs.camera_intrinsics as config


def generate_camera_model():
    cam_model = ds_msp.DoubleSphereCamera(
        fx=config.fx,
        fy=config.fy,
        cx=config.cx,
        cy=config.cy,
        xi=config.xi,
        alpha=config.alpha_ds,
        width=config.width,
        height=config.height,
    )

    return cam_model, cam_model.compute_K_new()


def undistort_images(
    image_path_list: list[Path],
    output_path: Path,
):
    """
    Undistort batches of images using the configured double-sphere camera model.
    """
    if image_path_list is None or len(image_path_list) == 0:
        raise ValueError("invalid input to undistort images")

    output_path.mkdir(parents=True, exist_ok=True)

    cam = generate_camera_model(should_flip=False)

    undistorted_path_list = []

    # Let the first image establish output intrinsics, then reuse them for the batch.
    K_new = None
    for input_path in image_path_list:
        img = cv2.imread(str(input_path))
        img, K_new = cam.undistort_image(img, K_new=K_new)

        cv2.imwrite(str(output_path / f"{input_path.stem}.jpg"), img)
        undistorted_path_list.append(output_path / f"{input_path.stem}.jpg")

    if undistorted_path_list is None or len(undistorted_path_list) == 0:
        raise ValueError("invalid input: no undistorted input found")

    if len(image_path_list) != len(undistorted_path_list):
        raise ValueError("invalid input: mismatch between input and undistorted input")

    return undistorted_path_list, K_new
