import cv2
from pupil_apriltags import Detector


class TagDetector:
    """
    Detects only the April Tags from the specified tag family.
    Returns a map of the tag id to their corners.


    """

    def __init__(
        self,
        tag_size: float,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        tag_family: str = "tag16h5",
        valid_tag_ids: set = {2},
        image_width: int = 3000,
        in_debug_mode: bool = False,
    ):
        self.valid_tag_ids = valid_tag_ids
        self.in_debug_mode = in_debug_mode
        self.tag_size = tag_size
        self.camera_params = tuple([fx, fy, cx, cy])
        self.img_width = image_width

        self.detector = Detector(
            families=tag_family,
            nthreads=1,
            quad_decimate=2.0,
            quad_sigma=0.8,
            debug=0 if not in_debug_mode else 1,
        )

    def detect_tags(self, input_img, should_flip_image: bool = False):

        if input_img is None:
            raise ValueError(
                "invalid input: april tags detector did not receive proper input"
            )

        img = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
        image_width = img.shape[1]
        if should_flip_image:
            img = cv2.flip(img, 1)

        detections = self.detector.detect(
            img,
            estimate_tag_pose=True,
            camera_params=self.camera_params,
            tag_size=self.tag_size,
        )

        # Keep known IDs with no corrected decoding bits; each value contains four corners.
        detections_dict = {
            detection.tag_id: detection.corners
            for detection in detections
            if detection.tag_id in self.valid_tag_ids and detection.hamming == 0
        }

        # Map mirrored detections back to the original input-image coordinates.
        if should_flip_image:
            for tag_id, corners in detections_dict.items():
                detections_dict[tag_id] = [
                    [image_width - 1 - c[0], c[1]] for c in corners
                ]

        return detections_dict
