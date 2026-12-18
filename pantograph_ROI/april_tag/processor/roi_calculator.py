# Project configured ROIs using the current pose or select the default ROI path.

import numpy as np
import cv2

import utils.visualiser as visualiser
import utils.roi_rectifier as roi_utils


from pnp import pnp_solver


def add_default_roi(frame, roi_2d,def_roi, roi_colours):
    for passenger, roi in roi_2d.items():
        visualiser.draw_roi(
            frame,
            np.array(roi, dtype=np.int32).reshape(-1, 4, 2),
            roi_colours[passenger],
        )

def clip_roi_to_image(projected_points, frame_shape,target_width,target_height):
    frame_height, frame_width = frame_shape

    pts = projected_points.reshape(-1, 2).copy()
    max_x = np.max(pts[:, 0])
    min_x = np.min(pts[:,0])
    max_y = np.max(pts[:, 1])
    min_y = np.min(pts[:, 1])

    change= False

    # If any X co-ordinate > frame_width, shift all X co-ordinates to the left by the difference.
    max_x = np.max(pts[:, 0])
    min_x = np.min(pts[:,0])
    if max_x > frame_width:
        visible_width = frame_width - min_x

        ## if ROI width inside the frame is <=target width, move entire ROI by frame_width-max_x ##
        # if visible_width <= target_width:
        #     pts[:, 0] -= max_x - frame_width
        # else:
        #      pts[1, 0] = min(pts[1, 0], frame_width)
        #      pts[2, 0] = min(pts[2, 0], frame_width)
            

        ## if ROI width is less than target width move ROI to(target width- roi wisth inside the frame) ##
        if visible_width < target_width:
            pts[:,0] -=target_width- visible_width
            change=True

            
    
    max_y = np.max(pts[:, 1])
    min_y = np.min(pts[:, 1])

    if max_y > frame_height:
        visible_height = frame_height - max(min_y, 0)
        change=True

        ## if ROI height inside the frame is <=target height, move entire ROI by frame_height-max_y ##
        # if visible_height < target_height:
        #     pts[:, 1] -= max_y - frame_height
        # else:
        #     pts[2, 1] = min(pts[2, 1], frame_height)
        #     pts[3, 1] = min(pts[3, 1], frame_height)
            

        ## if ROI height is less than target height move ROI to(target height- roi height inside the frame) ##       
        if visible_height < target_height:
            pts[:,1] -=target_height - visible_height
            change = True
        
    
    if min_y < 0:
        visible_height = max(max_y, 0)

        ## if ROI height inside the frame is <=target height, move entire ROI by 0-min_y ##
        # if visible_height < target_height:
        #     offset_y = 0 - min_y
        #     pts[:, 1] += offset_y
        # else:
        #     pts[0, 1] = max(pts[0, 1], 0)
        #     pts[1, 1] = max(pts[1, 1], 0)
                
        ## if ROI height is less than target height move ROI to(target height- roi height inside the frame) ##    
        if visible_height < target_height:  
            pts[:, 1] +=target_height - visible_height
            change = True
            

    # Clamp Y co-ordinate of top-left and top-right corners to 0, if required.
    pts[0, 1] = max(pts[0, 1], 0)
    pts[1, 1] = max(pts[1, 1], 0)

    # Clamp Y co-ordinate of bottom-left and bottom-right corners to frame_height, if required.
    pts[2, 1] = min(pts[2, 1], frame_height)
    pts[3, 1] = min(pts[3, 1], frame_height)


    if not change:
        return None

    return pts.reshape(-1, 1, 2)
 

def is_roi_outside(projected_points, frame_shape):
    pts = projected_points.reshape(-1, 2).copy()
    frame_height, frame_width = frame_shape

    max_x = np.max(pts[:, 0])
    min_x = np.min(pts[:,0])
    max_y = np.max(pts[:, 1])
    min_y = np.min(pts[:, 1])

    return (min_x < 0 or max_x >= frame_width or min_y < 0 or max_y >= frame_height)



def get_updated_roi(
    frame,
    pnp_input,
    last_used_pnp,
    first_tvec,
    K,
    distortion_coeffs,
    roi_2d,
    def_roi,
    roi_3d,
    roi_colours,
    roi_dimensions,
    in_debug_mode,
):

    
    pnp_result = pnp_solver.pnp_solver(
        input=pnp_input,
        previous_result=last_used_pnp,
        K=K,
        distortion_coeffs=distortion_coeffs,
        enable_debug=in_debug_mode,
    )
    # print(pnp_result.was_pnp_successful)

    # print(pnp_result.tvec)
    rvec = np.asarray(pnp_result.rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(pnp_result.tvec, dtype=np.float64).reshape(3, 1)

    if first_tvec is None and pnp_result.was_pnp_successful:
        first_tvec = tvec.copy()

    # print("f",first_tvec)

    # if not pnp_result.was_pnp_successful and not pnp_result.did_use_previous:
    #     return (
    #         add_default_roi(frame=frame, roi_2d=roi_2d, roi_colours=roi_colours),
    #         pnp_result, first_tvec
    #     )
   

    for passenger, pts in def_roi.items():
        roi_pts = np.array(pts, dtype=np.float32).reshape(-1, 2)

        # print("org",pnp_result.tvec)

        # new_roi_pts, _ = cv2.projectPoints(
        #     roi_pts,
        #     pnp_result.rvec,
        #     pnp_result.tvec,
        #     # np.asarray([[0.0],[0.0],[0.0]],dtype=np.float32),
        #     K,
        #     distortion_coeffs,
        # )

        dimensions = roi_dimensions[passenger]


        # Preserve projected position and orientation while enforcing configured pixel size.
        
        # roi_box = roi_utils.get_consistent_rect_roi(
        #     new_roi_pts, dimensions[0], dimensions[1]
        # )

        # visible_roi = clip_roi_to_image(new_roi_pts, frame.shape[:2], target_width=dimensions[0],target_height=dimensions[1])

        
        ## ADD DEFAULT ROI##
        # if is_roi_outside(new_roi_pts,frame.shape[:2]):
        #     visualiser.draw_roi(frame, def_roi[passenger], (0,255,255))
        #     # visualiser.draw_roi(frame, new_roi_pts, (255, 255, 0))
        # else:
        #     visualiser.draw_roi(frame, new_roi_pts, (255, 255, 0))
        
        # if visible_roi is not None:
        #     visualiser.draw_roi(frame, visible_roi, (0,255,255))
        #     visualiser.draw_roi(frame, new_roi_pts, (255, 255, 0))
        # else:
        #     visualiser.draw_roi(frame, new_roi_pts, (255, 255, 0))


        #Draw projected points#
        # visualiser.draw_circle(frame,new_roi_pts, (0, 0, 255))

        visualiser.draw_roi(frame, roi_pts, roi_colours[passenger], label=passenger)

        # for passenger, pts in def_roi.items():
        #     roi_pts = np.array(pts, dtype=np.float32).reshape(-1, 1, 3)
        #     visualiser.draw_roi(frame, new_roi_pts, roi_colours[passenger], label=passenger)

    return frame, pnp_result, pnp_result.tvec, rvec 