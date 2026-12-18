import numpy as np
import cv2

from schemas.pnp_output import PnPDebugData


def draw_pnp_debug_overlay(debug_frame: np.ndarray, debug_data: PnPDebugData):
    # Drawing mutates the image; pass a copy to preserve the original.
    for i, (det_pt, proj_pt, label) in enumerate(
        zip(
            debug_data.used_image_points,
            debug_data.projected_image_points,
            debug_data.used_labels,
        )
    ):
        det_pt = det_pt.astype(int)
        proj_pt = proj_pt.astype(int)

        # Calculate distance for this specific point
        dist = np.linalg.norm(det_pt - proj_pt)

        # Color coding based on distance
        if dist < 5:
            color = (0, 255, 0)  # Green
        elif dist < 10:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red

        # Draw line connecting Detected -> Projected
        cv2.line(debug_frame, det_pt, proj_pt, color, 2)

        # Draw Detected Point (Circle)
        cv2.circle(debug_frame, det_pt, 5, (255, 0, 255), -1)

        # Draw Projected Point (X mark)
        cv2.drawMarker(debug_frame, proj_pt, color, cv2.MARKER_CROSS, 10, 2)

        # Label the point
        cv2.putText(
            debug_frame,
            f"{label}: {dist:.1f}px",
            (det_pt[0] + 10, det_pt[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    # The displayed solver score is global L2 residual divided by point count.
    # Put overall error in top left
    cv2.putText(
        debug_frame,
        f"Avg Reprojection Error: {debug_data.reprojection_error:.2f}px",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2,
    )

    return debug_frame


def draw_april_tags_overlay(
    frame, tag_colours: dict[int:tuple], detections: dict[int:list]
):
    for tag_id, corners in detections.items():
        cv2.polylines(
            frame,
            [np.array(corners, dtype=np.int32)],
            isClosed=True,
            color=tag_colours[tag_id],
            thickness=3,
        )

    return frame


# Draw one four-corner polygon shaped (1, 4, 2), modifying frame in place.
def draw_roi(frame, points_2d, colour, label=None):
    cv2.polylines(
        frame,
        [np.array(points_2d).astype(np.int32)],
        True,
        colour,
        2,
        cv2.LINE_AA,
    )

    if label is not None:
        pts=np.array(points_2d).reshape(-1, 2).astype(np.int32)
        x, y=pts[0]
        cv2.putText(
            frame,
            label,
            (x,y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            colour,
            1,
            cv2.LINE_AA 
        )


# def draw_circle(frame,points_2d,colour):
#     cv2.circle(frame, [np.array(points_2d).reshape(-1,2).astype(np.int32)], 5, (0, 0, 255), -1)

def draw_circle(frame, points_2d, colour=(0, 0, 255)):
    points = points_2d.reshape(-1, 2)


    for point in points:
        x, y = point

        cv2.circle(
            frame,
            (int(x), int(y)),
            7,
            colour,
            -1
        )

    return frame
