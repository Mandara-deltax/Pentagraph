import cv2
import numpy as np
from pathlib import Path
import glob
import os

def calibrate():
    Root=Path(__file__).parent.parent
    calib_path=Root/"calib_path"/"webcam"
    input=Root/"input"

    np.set_printoptions(suppress=True, precision=8)
    nrow=5
    ncol=6
    criteria= (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    worldpts= np.zeros((nrow*ncol, 3), np.float32)
    worldpts[:,:2]= np.mgrid[0:nrow,0:ncol].T.reshape(-1,2) *24

    obj_pt_3d=[]
    img_pt_2d=[]

    image_file= glob.glob("input/webcam/cam1/*.jpg")
    
    
    for image in image_file:
        img=cv2.imread(image)
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret, corners=cv2.findChessboardCorners(gray,(nrow,ncol),None)
        if ret==True:
            obj_pt_3d.append(worldpts)
            corners2=cv2.cornerSubPix(gray,corners,(3,3),(-1,-1),criteria)
            img_pt_2d.append(corners2)

            img=cv2.drawChessboardCorners(img,(nrow,ncol),corners,ret)
            img2=cv2.drawChessboardCorners(img,(nrow,ncol),corners2,ret)
            # img = cv2.resize(img, (960, 540))
            name=os.path.basename(image)
            path=calib_path/"corner_detected"
            path2=calib_path/"sub_pixel"
            filename=os.path.join(path,f"{name}")
            filename2=os.path.join(path2,f"{name}")
            # out=calib_path/"img.jpg"
            # out1=calib_path/"process"/"img2.jpg"
            # cv2.imshow("chessboard", img)
            # cv2.waitKey(500)
            cv2.imwrite(filename, img)
            cv2.imwrite(filename2,img2)
    cv2.destroyAllWindows()

    reperror, camMatrix, distcoeff, rvecs, tvecs = cv2.calibrateCamera(obj_pt_3d,img_pt_2d,gray.shape[::-1],None,None)
    i = 43  # First successfully detected calibration image
    projected_points, _ = cv2.projectPoints(
            obj_pt_3d[i],
            rvecs[i],
            tvecs[i],
            camMatrix,
            distcoeff
        )

    
    projected_points = projected_points.reshape(-1, 2)
    detected_points = img_pt_2d[i].reshape(-1, 2)
# Project 3D object points to 2D
    detected_points = img_pt_2d[i].reshape(-1, 2)
    print("3D object points:\n", obj_pt_3d[i])
    print("Actual 2D points:\n", detected_points)
    print("Projected 2D points:\n", projected_points)

    print(f"Camera Matrix:\n{camMatrix}")
    print(f"Distortion coeff:\n{distcoeff}")
    print(f"Reprojection error: {reperror}")

    img_path = input / "webcam"/"cam1"/ "1014.jpg"

    img = cv2.imread(img_path)

    # Actual detected corners - Green
    for x, y in detected_points:
        cv2.circle(img, (round(x), round(y)),
                5, (0, 255, 0), -1)

    # Projected corners - Red
    for x, y in projected_points:
        cv2.circle(img, (round(x), round(y)),
                8, (0, 0, 255), 2)

    cv2.imwrite(calib_path/"projected_points3.jpg", img)
   


    print("3D object points:\n", obj_pt_3d[i])
    print("Actual 2D points:\n", detected_points)
    print("Projected 2D points:\n", projected_points)

    print(f"Camera Matrix:\n{camMatrix}")
    print(f"Distortion coeff:\n{distcoeff}")
    print(f"Reprojection error: {reperror}")

    np.savez(
        calib_path/"CameraMatrix",
        CameraMatrix=camMatrix,
        DistortionCoeff=distcoeff,
        RotationalV=rvecs,
        TranslationalV=tvecs,
    )

    return camMatrix, distcoeff

if __name__=="__main__":
    calibrate()