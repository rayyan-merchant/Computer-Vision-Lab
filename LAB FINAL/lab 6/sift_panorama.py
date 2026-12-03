# Automatic SIFT panorama: adjacent images, ratio test, RANSAC and translated canvas.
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

def stitch_pair(left,right):
    sift=cv2.SIFT_create(); a,da=sift.detectAndCompute(left,None); b,db=sift.detectAndCompute(right,None)
    if da is None or db is None or len(da)<2: raise ValueError('Not enough descriptors')
    good=[p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(db,da,k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
    if len(good)<4: raise ValueError('Not enough overlap/matches')
    H,m=cv2.findHomography(np.float32([b[x.queryIdx].pt for x in good]),np.float32([a[x.trainIdx].pt for x in good]),cv2.RANSAC,4)
    if H is None or m.sum()<4: raise ValueError('Homography failed')
    hl,wl=left.shape[:2]; hr,wr=right.shape[:2]
    corners=lambda w,h: np.float32([[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]])
    points=np.vstack([corners(wl,hl)[0],cv2.perspectiveTransform(corners(wr,hr),H)[0]])
    lo=np.floor(points.min(0)).astype(int); hi=np.ceil(points.max(0)).astype(int); size=tuple((hi-lo+1).tolist())
    if max(size)>12000: raise ValueError('Unreasonable panorama extent; check matches')
    T=np.array([[1,0,-lo[0]],[0,1,-lo[1]],[0,0,1]],float); out=cv2.warpPerspective(right,T@H,size)
    mask=cv2.warpPerspective(np.full((hr,wr),255,np.uint8),T@H,size,flags=cv2.INTER_NEAREST)>0
    x,y=-lo; roi=out[y:y+hl,x:x+wl]; overlap=mask[y:y+hl,x:x+wl]; roi[~overlap]=left[~overlap]; roi[overlap]=cv2.addWeighted(roi,.5,left,.5,0)[overlap]
    return out

if __name__=='__main__':
    img=load(); w=img.shape[1]; images=[img[:,:int(.75*w)],img[:,int(.25*w):]] # EDIT: [load('left.jpg'),load('right.jpg'),...]
    pano=images[0]
    for next_img in images[1:]: pano=stitch_pair(pano,next_img)
    cv2.imwrite('panorama.png',pano); show(panorama=pano)
    # Homography works best with planar scenes or camera rotation; parallax causes ghosting.
