# Tasks 8–10: document unwarp, manual four-point panorama and painting insertion.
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

def rectangle(w,h): return np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
def perspective(img,src,dst,size):
    H=cv2.getPerspectiveTransform(np.float32(src),np.float32(dst))
    return cv2.warpPerspective(img,H,size), H

def unwarp(img,corners,size=(400,300)):
    return perspective(img,corners,rectangle(*size),size)

def panorama(left,right,points_left,points_right):
    # Corresponding points must represent the same scene landmarks.
    H,mask=cv2.findHomography(np.float32(points_right),np.float32(points_left),cv2.RANSAC,4)
    if H is None: raise ValueError('Homography failed')
    hl,wl=left.shape[:2]; hr,wr=right.shape[:2]
    corners=cv2.perspectiveTransform(rectangle(wr,hr)[None],H)[0]
    allpts=np.vstack([corners,rectangle(wl,hl)]); lo=np.floor(allpts.min(0)).astype(int); hi=np.ceil(allpts.max(0)).astype(int)
    T=np.array([[1,0,-lo[0]],[0,1,-lo[1]],[0,0,1]],float)
    size=tuple((hi-lo+1).tolist()); out=cv2.warpPerspective(right,T@H,size)
    maskr=cv2.warpPerspective(np.full((hr,wr),255,np.uint8),T@H,size,flags=cv2.INTER_NEAREST)
    x,y=-lo; roi=out[y:y+hl,x:x+wl]; overlap=maskr[y:y+hl,x:x+wl]>0
    roi[~overlap]=left[~overlap]; roi[overlap]=cv2.addWeighted(roi,.5,left,.5,0)[overlap]
    return out

def insert_painting(background,painting,quad):
    # Explicit scale, then rigid translation, then projective mapping.
    small=cv2.resize(painting,None,fx=.5,fy=.5); h,w=small.shape[:2]
    tx,ty=20,15; T=np.float32([[1,0,tx],[0,1,ty]])
    moved=cv2.warpAffine(small,T,(w+tx,h+ty)); source=rectangle(w,h)+[tx,ty]
    H=cv2.getPerspectiveTransform(np.float32(source),np.float32(quad)); bh,bw=background.shape[:2]
    warped=cv2.warpPerspective(moved,H,(bw,bh)); mask=np.zeros(moved.shape[:2],np.uint8); mask[ty:ty+h,tx:tx+w]=255
    mask=cv2.warpPerspective(mask,H,(bw,bh),flags=cv2.INTER_NEAREST)>0
    out=background.copy(); out[mask]=warped[mask]; return out

if __name__=='__main__':
    img=load(); h,w=img.shape[:2]
    # Replace with actual TL,TR,BR,BL corners of document/frame.
    corners=np.float32([[50,30],[w-60,50],[w-20,h-20],[30,h-40]])
    flat,H=unwarp(img,corners); print(H)
    # Demo overlap from same image; use your actual photos and matching points.
    left=img[:,:int(w*.7)]; right=img[:,int(w*.3):]; dx=int(w*.3)
    p=np.float32([[dx+5,10],[left.shape[1]-5,10],[left.shape[1]-5,h-10],[dx+5,h-10]])
    pano=panorama(left,right,p,p-[dx,0]); inserted=insert_painting(img,flat,corners)
    show(original=img,unwarped=flat,panorama=pano,painting=inserted)
