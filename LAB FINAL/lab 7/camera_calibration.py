# Calibrate checkerboard, reprojection error, save parameters, undistort image or webcam.
# Run this file independently; modify parameters in the main block.
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Change the input path to your exam image. Default demo is bundled.
IMAGE = Path(__file__).resolve().parents[1] / 'samples' / 'scene.png'

def load(path=IMAGE, gray=False):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(path)
    return img

def show(**images):
    # Matplotlib works in notebooks and local Python; no cv2.imshow required.
    n = len(images); cols = min(4, n); rows = (n+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows), squeeze=False)
    for ax, (name, img) in zip(axes.flat, images.items()):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim==3 else img, cmap='gray')
        ax.set_title(name); ax.axis('off')
    for ax in list(axes.flat)[n:]: ax.axis('off')
    fig.tight_layout(); fig.savefig('comparison.png', dpi=140); plt.show()

import glob

def calibrate(pattern='checkerboard/*.jpg',board=(6,9),square_size=1.0):
    # board=(inner corners along columns, rows), square_size in chosen physical unit.
    obj=np.zeros((board[0]*board[1],3),np.float32); obj[:,:2]=np.mgrid[0:board[0],0:board[1]].T.reshape(-1,2)*square_size
    objpoints=[]; imgpoints=[]; size=None
    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,30,.001)
    for path in sorted(glob.glob(pattern)):
        g=load(path,True)
        if size is None: size=g.shape[::-1]
        if size!=g.shape[::-1]: raise ValueError('All calibration images must have same resolution')
        found,corners=cv2.findChessboardCorners(g,board,cv2.CALIB_CB_ADAPTIVE_THRESH|cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            refined=cv2.cornerSubPix(g,corners,(11,11),(-1,-1),criteria); objpoints.append(obj.copy()); imgpoints.append(refined)
            vis=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); cv2.drawChessboardCorners(vis,board,refined,found); cv2.imwrite('corners.png',vis)
    if len(objpoints)<3: raise ValueError('Need at least 3 valid diverse views; aim for 15–30')
    rms,K,d,rvecs,tvecs=cv2.calibrateCamera(objpoints,imgpoints,size,None,None)
    errors=[]
    for objp,imgp,r,t in zip(objpoints,imgpoints,rvecs,tvecs):
        pred,_=cv2.projectPoints(objp,r,t,K,d); errors.extend(np.linalg.norm(imgp.reshape(-1,2)-pred.reshape(-1,2),axis=1))
    print('K:',K,'distortion:',d,'RMS:',rms,'mean reprojection error (px):',np.mean(errors),'views:',len(objpoints)); print('Extrinsics:',rvecs,tvecs)
    np.savez('calibration.npz',K=K,dist=d,rvecs=np.asarray(rvecs),tvecs=np.asarray(tvecs),size=size)
    return K,d,size

def undistort_live(path='calibration.npz',source=0):
    data=np.load(path); K,d=data['K'],data['dist']; w,h=map(int,data['size']); cap=cv2.VideoCapture(source); cap.set(3,w); cap.set(4,h)
    while cap.isOpened():
        ok,img=cap.read()
        if not ok: break
        if img.shape[:2]!=(h,w): cap.release(); raise ValueError('Camera resolution differs from calibration')
        corrected=cv2.undistort(img,K,d); cv2.imshow('original | corrected',np.hstack([img,corrected]))
        if cv2.waitKey(1)&255==ord('q'): break
    cap.release(); cv2.destroyAllWindows()

if __name__=='__main__':
    MODE='calibrate' # 'live' or 'image'
    if MODE=='calibrate': calibrate('checkerboard/*.jpg',(6,9),1.0)
    elif MODE=='live': undistort_live()
    else:
        data=np.load('calibration.npz'); img=load('test.jpg'); assert tuple(img.shape[1::-1])==tuple(data['size']); corrected=cv2.undistort(img,data['K'],data['dist']); show(original=img,undistorted=corrected); cv2.imwrite('undistorted.png',corrected)
