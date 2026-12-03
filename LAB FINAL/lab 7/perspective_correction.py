# Tilt simulation, reverse homography, document unwarping and 3D pinhole projection.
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

def apply_perspective_transform(img,src,dst,size):
    H=cv2.getPerspectiveTransform(np.float32(src),np.float32(dst)); return cv2.warpPerspective(img,H,size),H

def project(points,K,R,t):
    # World coordinates -> camera coordinates -> homogeneous pixel coordinates.
    camera=np.asarray(points)@R.T+np.asarray(t).reshape(1,3)
    if np.any(camera[:,2]<=0): raise ValueError('Points must be in front of camera')
    p=camera@K.T; return p[:,:2]/p[:,2:3]

if __name__=='__main__':
    img=load(); h,w=img.shape[:2]; rect=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    tilted=np.float32([[w*.2,h*.2],[w*.8,h*.2],[w-1,h-1],[0,h-1]])
    warp,H=apply_perspective_transform(img,rect,tilted,(w,h)); flat,Hinv=apply_perspective_transform(warp,tilted,rect,(w,h))
    # For actual skewed document, set source to four clicked corners and destination to rectangle.
    print('Homography:',H,'Inverse:',Hinv); show(original=img,tilted=warp,corrected=flat); cv2.imwrite('unwarped.png',flat)
    K=np.array([[800,0,w/2],[0,800,h/2],[0,0,1]]); print('Projection:',project([[1,1,5],[1,1,10]],K,np.eye(3),[0,0,0]))
