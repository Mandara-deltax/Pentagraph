from dataclasses import dataclass


@dataclass(frozen=True)
class PnPInput:
    # All three sequences must have matching lengths and corresponding row order.
    labels: list[str]
    img_pts: list
    obj_pts: list
