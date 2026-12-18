import numpy as np
import cv2


def get_consistent_rect_roi(corners, target_width, target_height):
    """
    Build a fixed-size rotated rectangle from projected ROI corners.
    """

    corners = corners.reshape(-1, 2)
    center = np.mean(corners, axis=0)

    # The first two corners define the top edge; corner ordering must be stable.
    top_edge = corners[1] - corners[0]
    angle = np.degrees(np.arctan2(top_edge[1], top_edge[0]))

    # Keep the projected center and angle, replacing perspective scaling with fixed dimensions.
    rect = ((center[0], center[1]), (target_width, target_height), angle)
    box = cv2.boxPoints(rect)

    return np.int32(box)
