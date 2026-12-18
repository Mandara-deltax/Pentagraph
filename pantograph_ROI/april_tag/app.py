# Run the configured image batch and place its output in a timestamped directory.

from pathlib import Path
from datetime import datetime

from configs import april_tags
from configs import camera_intrinsics

from processor import process_images

# Resolve input and output paths relative to this script, regardless of the working directory.
ROOT = Path(__file__).parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


def images():
    process_images.process_images(
        input_dir=INPUT_DIR / "3",
        # input_dir=INPUT_DIR / "video_frames_1",
        output_dir=OUTPUT_DIR / f"{timestamp}",
        distortion_coeffs=camera_intrinsics.DISTORTION_COEFFS,
        undistorted_K=camera_intrinsics.UNDISTORTED_K,
        april_tags_size=april_tags.TAG_SIZE,
        roi_3d=april_tags.APRIL_TAGS_ROI_3D_DICT,
        roi_2d=april_tags.APRIL_TAGS_ROI_2D_DICT,
        def_roi=april_tags.DEFAULT_ROI,
        roi_colours=april_tags.APRIL_TAGS_ROI_COLOURS,
        roi_dimensions=april_tags.APRIL_TAGS_ROI_DIMENSIONS,
        tag_colours=april_tags.TAG_COLOURS,
        in_debug_mode=True,
        should_undistort=True,
        should_flip=False,
    )

def video():
    process_images.process_video(

            video_path= INPUT_DIR/"img"/"1.mp4",
            output_video_path=OUTPUT_DIR / f"{timestamp}"/"out.mp4",
            output_dir= OUTPUT_DIR / f"{timestamp}",
            distortion_coeffs=camera_intrinsics.DISTORTION_COEFFS,
            undistorted_K=camera_intrinsics.K,
            april_tags_size=april_tags.TAG_SIZE,
            roi_3d=april_tags.APRIL_TAGS_ROI_3D_DICT,
            roi_2d=april_tags.APRIL_TAGS_ROI_2D_DICT,
            def_roi=april_tags.DEFAULT_ROI,
            roi_colours=april_tags.APRIL_TAGS_ROI_COLOURS,
            roi_dimensions=april_tags.APRIL_TAGS_ROI_DIMENSIONS,
            tag_colours=april_tags.TAG_COLOURS,
            in_debug_mode=True,
            should_undistort=False,
            should_flip=True,
            frame_frequency=1,
            output_fps= 1.0,
        )
    

if __name__ == "__main__":
    # images()
    video()
