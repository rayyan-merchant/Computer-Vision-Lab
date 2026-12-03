# Tasks 1–7: scale, rotation, shear, translation, rigid, similarity, general affine; no clipping for fitted canvas.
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

def translation(tx, ty):
    return np.array([[1,0,tx],[0,1,ty],[0,0,1]], float)

def rotation(degrees):
    # Positive angle is visually counterclockwise in image coordinates.
    a=np.deg2rad(degrees); c,s=np.cos(a),np.sin(a)
    return np.array([[c,s,0],[-s,c,0],[0,0,1]],float)

def scale(sx,sy): return np.diag([sx,sy,1.])
def shear(shx,shy=0): return np.array([[1,shx,0],[shy,1,0],[0,0,1]],float)
def around(M,cx,cy): return translation(cx,cy) @ M @ translation(-cx,-cy)
def transform_points(points,M):
    p=np.c_[points,np.ones(len(points))] @ M.T
    return p[:,:2]/p[:,2:3]

def warp(img,M,fit=False):
    h,w=img.shape[:2]
    if fit:
        corners=transform_points(np.array([[0,0],[w,0],[w,h],[0,h]]),M)
        lo=np.floor(corners.min(0)); hi=np.ceil(corners.max(0))
        M=translation(*(-lo)) @ M; w,h=map(int,hi-lo)
    return cv2.warpAffine(img,M[:2],(w,h),flags=cv2.INTER_LINEAR)

def affine_from_3(src,dst):
    # Solve the six unknowns manually: [x,y,1] @ A = [x',y'].
    A=np.linalg.solve(np.c_[src,np.ones(3)],dst).T
    return np.vstack([A,[0,0,1]])

if __name__=='__main__':
    img=load(); h,w=img.shape[:2]; cx,cy=w/2,h/2
    S=scale(3,3)  # fingerprint 300% of original
    R=around(rotation(-45),cx,cy)  # correct opposite known tilt
    H=shear(-.35) # negative horizontal shear corrects right slant
    T=translation(150,80) # map moved right/down; fixed canvas
    rigid=translation(30,20) @ around(rotation(25),cx,cy)
    similarity=translation(30,20) @ around(rotation(25) @ scale(.7,.7),cx,cy)
    A=affine_from_3(np.array([[0,0],[w-1,0],[0,h-1]]),np.array([[20,15],[w-20,35],[40,h-15]]))
    print('Affine matrix:',A); print('Homogeneous point:',transform_points([[10,20]],T))
    show(original=img,scale=warp(img,S,True),rotation=warp(img,R,True),shear=warp(img,H,True),translation=warp(img,T),rigid=warp(img,rigid),similarity=warp(img,similarity),affine=warp(img,A))
