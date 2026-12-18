1# Prepare images, detect tags, and track ROIs against a fixed reference frame.

import cv2
import numpy as np
from pathlib import Path


from detector import pupil_detector
from utils import visualiser
from utils import undistorter
from utils import generate_obj_points
from utils.generate_obj_points import generate_tag_object_points
from .roi_calculator import get_updated_roi
from .pnp_input_processor import gather_pnp_input
from pnp.pnp_solver import rvec_to_degrees
from utils.generate_obj_points import generate_roi_3d_from_reference

def process_video(
    video_path: Path,
    output_video_path: Path,
    output_dir: Path,
    undistorted_K,
    distortion_coeffs,
    april_tags_size: float,
    roi_3d: dict[str:list],
    roi_2d: dict[str:list],
    def_roi: dict[str:list],
    roi_colours: dict[str:tuple],
    roi_dimensions: dict[str:list],
    tag_colours: dict[str:tuple],
    should_undistort: bool = False,
    should_flip: bool = False,
    frame_frequency: int=1,
    in_debug_mode: bool = False,
    output_fps: float = 1.0,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    K = undistorted_K
    cam_model = None

    if should_undistort:
        cam_model, updated_K = undistorter.generate_camera_model()
        K = updated_K

    apriltag_detector = pupil_detector.TagDetector(
            tag_size=april_tags_size,
            fx=K[0][0],
            fy=K[1][1],
            cx=K[0][2],
            cy=K[1][2],
        )

    if in_debug_mode:
            undistorted_dir = output_dir / "undistorted"
            undistorted_dir.mkdir(parents=True, exist_ok=True)
    
            apriltags_detections_dir = output_dir / "apriltags_detections"
            apriltags_detections_dir.mkdir(parents=True, exist_ok=True)
    
            reprojections_dir = output_dir / "reprojections"
            reprojections_dir.mkdir(parents=True, exist_ok=True)
    
    writer = None
    out_h = None
    out_w = None

   
    last_used_pnp = None
    object_points = None

    reprojection_errors_list = []
    previous_pnp_used_count = 0
    successful_pnp_count = 0

    frame_number = 0
    first_tvec= None


    while True:
        ret, frame = cap.read()

        if not ret:
            break


        if frame_number % frame_frequency != 0:
            frame_number += 1
            continue

        # Undistort the image
        if should_undistort and cam_model is not None:
            undistorted, _ = cam_model.undistort_image(frame, K)

            if in_debug_mode and undistorted_dir.exists():
                cv2.imwrite(str(undistorted_dir / f"{frame_number}.jpg"), undistorted)

            frame = undistorted

        detections = apriltag_detector.detect_tags(frame, should_flip_image=should_flip)

        if in_debug_mode and apriltags_detections_dir.exists():
            cv2.imwrite(
                str(apriltags_detections_dir / f"{frame_number}.jpg"),
                visualiser.draw_april_tags_overlay(
                    frame.copy(), tag_colours=tag_colours, detections=detections
                ),
            )

        # Initialize the reference once from the first processed frame, even if empty.
        # Appending z=1 creates a synthetic plane in pixel units, not metric geometry.
        if object_points is None:
            object_points = {}
            for tag_id, corners in detections.items():
                object_points[tag_id] = generate_obj_points.add_depth(
                    corners, depth_value=1
                )
                # object_points[tag_id] = generate_tag_object_points(tag_size=april_tags_size)
        

        if object_points is None:
            frame_number += 1
            continue

        # # Generate ROI 3D points only once
        # if frame_number == 0 and roi_3d is None:

        #     tag_id = 2

        #     if tag_id not in detections:
        #         raise ValueError(
        #             "AprilTag not detected in reference frame"
        #         )

        #     obj_pts = np.asarray(
        #         object_points[tag_id],
        #         dtype=np.float64
        #     ).reshape(4, 3)

        #     img_pts = np.asarray(
        #         detections[tag_id],
        #         dtype=np.float64
        #     ).reshape(4, 2)

        #     success, reference_rvec, reference_tvec = cv2.solvePnP(
        #         obj_pts,
        #         img_pts,
        #         K,
        #         distortion_coeffs,
        #         flags=cv2.SOLVEPNP_IPPE_SQUARE
        #     )

        #     if not success:
        #         raise ValueError("Reference PnP failed")

        #     # Generate ROI points in AprilTag coordinate system
        #     roi_3d = generate_roi_3d_from_reference(
        #         roi_2d=roi_2d,
        #         reference_rvec=reference_rvec,
        #         reference_tvec=reference_tvec,
        #         K=K,
        #         distortion_coeffs=distortion_coeffs
        #     )

        # print("Generated ROI 3D points:", roi_3d)
        roi_annotated_frame, pnp_results, tvec,rvec = get_updated_roi(
            frame=frame.copy(),
            pnp_input=gather_pnp_input(
                detections=detections, obj_pts_config=object_points
            ),
            last_used_pnp=last_used_pnp,
            K=K,
            distortion_coeffs=distortion_coeffs,
            first_tvec=first_tvec,
            roi_2d=roi_2d,
            roi_3d=roi_3d,
            roi_colours=roi_colours,
            def_roi=def_roi,
            roi_dimensions=roi_dimensions,
            in_debug_mode=in_debug_mode,
        )

        txt_path= output_dir/"tvec.txt"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        roll, pitch, yaw = rvec_to_degrees(rvec)
        with open(txt_path, "a") as f:
            if pnp_results.tvec is not None:
                tvec= pnp_results.tvec.reshape(-1)
                f.write(f"frame:{frame_number}\n"
                        f"tvec:\n"
                        f"x={ tvec[0]}\n"
                        f"y={ tvec[1]}\n"
                        f"z={ tvec[2]}\n\n")

            if pnp_results.rvec is not None:
                f.write(f"Rotation values\n"
                        f"x={ roll}\n"
                        f"y={ pitch}\n"
                        f"z={ yaw}\n\n")


        message = "PnP"

        # Only a newly accepted solve replaces the baseline; reuse and failure preserve it.
        if pnp_results.was_pnp_successful:
            message = "PnP - Updated"
            color = (0, 255, 0)
            successful_pnp_count += 1
            last_used_pnp = pnp_results
           

        if pnp_results.did_use_previous:
            message = "PnP - Previous"
            color = (205, 0, 0)
            previous_pnp_used_count += 1

        # cv2.putText(
        #     roi_annotated_frame,
        #     message,
        #     (1700, 50),
        #     cv2.FONT_HERSHEY_PLAIN,
        #     1.5,
        #     # (0, 0, 255),
        #     color,
        #     3,
        # )

        cv2.putText(
            roi_annotated_frame,
            f"Frame: {frame_number}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
        )

        # Annotated images are written only when debug mode is enabled.
        if in_debug_mode:
            if pnp_results.debug_information is not None and reprojections_dir.exists():
                debug_overlay = visualiser.draw_pnp_debug_overlay(
                    frame.copy(), pnp_results.debug_information
                )
                cv2.imwrite(
                    str(reprojections_dir / f"{frame_number}.jpg"), debug_overlay
                )

                reprojection_errors_list.append(
                    pnp_results.debug_information.reprojection_error
                )

        if writer is None:
            out_h, out_w = roi_annotated_frame.shape[:2]

            writer = cv2.VideoWriter(
                str(output_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                output_fps,
                (out_w, out_h),
            )

        writer.write(roi_annotated_frame)


        frame_number += 1
        # if frame_number==100:
        #     break

        cv2.imwrite(str(output_dir / f"{frame_number}.jpg"), roi_annotated_frame)
        
    cap.release()
    writer.release()

    if in_debug_mode:
        print("Number of images processed: ", frame_number)
        print("Count of Successful PnP: ", successful_pnp_count)
        print("Count of Previous PnP used: ", previous_pnp_used_count)
        print("==============")
        print("Max Reprojection Error: ", max(reprojection_errors_list))
        print("Min Reprojection Error: ", min(reprojection_errors_list))

    txt_path = output_dir / "result.txt"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(txt_path, "w") as f:
        f.write(f"Number of images processed: {frame_number}\n")
        f.write(f"Count of Successful PnP: {successful_pnp_count}\n")
        f.write(f"Count of Previous PnP used: {previous_pnp_used_count}\n")
        if reprojection_errors_list:
            f.write(
                f"Max Reprojection Error:" f"{max(reprojection_errors_list): .3f}\n"
            )
            f.write(
                f"Min Reprojection Error:" f"{min(reprojection_errors_list): .4f}\n"
            )
            f.write(
                f"Average Reprojection Error:"
                f"{np.mean(reprojection_errors_list): .3f}\n"
            )

    print(f"txt saved: {txt_path}")


def process_images(
    input_dir: Path,
    output_dir: Path,
    undistorted_K,
    distortion_coeffs,
    april_tags_size: float,
    roi_3d: dict[str:list],
    roi_2d: dict[str:list],
    def_roi: dict[str:list],
    roi_colours: dict[str:tuple],
    roi_dimensions: dict[str:list],
    tag_colours: dict[str:tuple],
    should_undistort: bool = False,
    should_flip: bool = False,
    in_debug_mode: bool = False,
):

    first_tvec= None

    if not input_dir.exists():
        raise FileNotFoundError(f"Invalid input directory: {input_dir}")

    input_paths = sorted(input_dir.rglob("*.jpg"))
    if len(input_paths) == 0:
        raise ValueError("invalid input: no images found in ", str(input_dir))

    K = undistorted_K

    # Use the returned undistorted intrinsics for subsequent image-space calculations.
    if should_undistort:
        cam_model, updated_K = undistorter.generate_camera_model()
        K = updated_K

    apriltag_detector = pupil_detector.TagDetector(
        tag_size=april_tags_size,
        fx=K[0][0],
        fy=K[1][1],
        cx=K[0][2],
        cy=K[1][2],
    )

    last_used_pnp = None
    object_points = None

    reprojection_errors_list = []
    previous_pnp_used_count = 0
    successful_pnp_count = 0

    if in_debug_mode:
        undistorted_dir = output_dir / "undistorted"
        undistorted_dir.mkdir(parents=True, exist_ok=True)

        apriltags_detections_dir = output_dir / "apriltags_detections"
        apriltags_detections_dir.mkdir(parents=True, exist_ok=True)

        reprojections_dir = output_dir / "reprojections"
        reprojections_dir.mkdir(parents=True, exist_ok=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    for ip_path in input_paths:
        frame = cv2.imread(str(ip_path))

        # Undistort the image
        if should_undistort and cam_model is not None:
            undistorted, _ = cam_model.undistort_image(frame, K)

            if in_debug_mode and undistorted_dir.exists():
                cv2.imwrite(str(undistorted_dir / f"{ip_path.stem}.jpg"), undistorted)

            frame = undistorted

        detections = apriltag_detector.detect_tags(frame, should_flip_image=should_flip)

        if in_debug_mode and apriltags_detections_dir.exists():
            cv2.imwrite(
                str(apriltags_detections_dir / f"{ip_path.stem}.jpg"),
                visualiser.draw_april_tags_overlay(
                    frame.copy(), tag_colours=tag_colours, detections=detections
                ),
            )

        # Initialize the reference once from the first processed frame, even if empty.
        # Appending z=1 creates a synthetic plane in pixel units, not metric geometry.
        if object_points is None:
            object_points = {}
            for tag_id, corners in detections.items():
                object_points[tag_id] = generate_obj_points.add_depth(
                    corners, depth_value=1
                )
       
        roi_annotated_frame, pnp_results, first_tvec = get_updated_roi(
            frame=frame.copy(),
            pnp_input=gather_pnp_input(
                detections=detections, obj_pts_config=object_points
            ),
            last_used_pnp=last_used_pnp,
            K=K,
            first_tvec=first_tvec,
            distortion_coeffs=distortion_coeffs,
            roi_2d=roi_2d,
            roi_3d=roi_3d,
            roi_colours=roi_colours,
            def_roi=def_roi,
            roi_dimensions=roi_dimensions,
            in_debug_mode=in_debug_mode,
        )

        message = "PnP"

        # Only a newly accepted solve replaces the baseline; reuse and failure preserve it.
        if pnp_results.was_pnp_successful:
            message = "PnP - Updated"
            color = (0, 255, 0)
            successful_pnp_count += 1
            if last_used_pnp is None and frame =="":
                last_used_pnp = pnp_results
           

        if pnp_results.did_use_previous:
            message = "PnP - Previous"
            color = (205, 0, 0)
            previous_pnp_used_count += 1

        cv2.putText(
            roi_annotated_frame,
            message,
            (1700, 50),
            cv2.FONT_HERSHEY_PLAIN,
            1.5,
            # (0, 0, 255),
            color,
            3,
        )

        cv2.putText(
            roi_annotated_frame,
            f"Frame: {ip_path.stem}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
        )

        # Annotated images are written only when debug mode is enabled.
        if in_debug_mode:
            if pnp_results.debug_information is not None and reprojections_dir.exists():
                debug_overlay = visualiser.draw_pnp_debug_overlay(
                    frame.copy(), pnp_results.debug_information
                )
                cv2.imwrite(
                    str(reprojections_dir / f"{ip_path.stem}.jpg"), debug_overlay
                )

                reprojection_errors_list.append(
                    pnp_results.debug_information.reprojection_error
                )

        cv2.imwrite(str(output_dir / f"{ip_path.stem}.jpg"), roi_annotated_frame)

    if in_debug_mode:
        print("Number of images processed: ", len(input_paths))
        print("Count of Successful PnP: ", successful_pnp_count)
        print("Count of Previous PnP used: ", previous_pnp_used_count)
        print("==============")
        print("Max Reprojection Error: ", max(reprojection_errors_list))
        print("Min Reprojection Error: ", min(reprojection_errors_list))

    txt_path = output_dir / "result.txt"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(txt_path, "w") as f:
        f.write(f"Number of images processed: {len(input_paths)}\n")
        f.write(f"Count of Successful PnP: {successful_pnp_count}\n")
        f.write(f"Count of Previous PnP used: {previous_pnp_used_count}\n")
        if reprojection_errors_list:
            f.write(
                f"Max Reprojection Error:" f"{max(reprojection_errors_list): .3f}\n"
            )
            f.write(
                f"Min Reprojection Error:" f"{min(reprojection_errors_list): .4f}\n"
            )
            f.write(
                f"Average Reprojection Error:"
                f"{np.mean(reprojection_errors_list): .3f}\n"
            )

    print(f"txt saved: {txt_path}")
