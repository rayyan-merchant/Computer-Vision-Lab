# Sobel, Prewitt, Scharr, Laplacian/LoG zero crossings, Canny, Harris and Shi-Tomasi.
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

def edges(gray,low=50,high=150):
    g=cv2.GaussianBlur(gray,(5,5),1)
    sx=cv2.Sobel(g,cv2.CV_32F,1,0); sy=cv2.Sobel(g,cv2.CV_32F,0,1)
    px=cv2.filter2D(g,cv2.CV_32F,np.float32([[-1,0,1]]*3)); py=cv2.filter2D(g,cv2.CV_32F,np.float32([[-1,-1,-1],[0,0,0],[1,1,1]]))
    cx=cv2.Scharr(g,cv2.CV_32F,1,0); cy=cv2.Scharr(g,cv2.CV_32F,0,1)
    log=cv2.Laplacian(g,cv2.CV_32F,ksize=3); mx=cv2.dilate(log,np.ones((3,3),np.uint8)); mn=cv2.erode(log,np.ones((3,3),np.uint8))
    zero=((mx>0)&(mn<0)&(mx-mn>20)).astype(np.uint8)*255
    return dict(Sobel=cv2.magnitude(sx,sy),Prewitt=cv2.magnitude(px,py),Scharr=cv2.magnitude(cx,cy),LoG=zero,Canny=cv2.Canny(g,low,high))

if __name__=='__main__':
    img=load(); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    harris=img.copy(); r=cv2.cornerHarris(np.float32(g),2,3,.04); harris[r>.01*r.max()]=(0,0,255)
    shi=img.copy(); corners=cv2.goodFeaturesToTrack(g,100,.01,10)
    if corners is not None:
        for x,y in corners.reshape(-1,2).astype(int): cv2.circle(shi,(x,y),4,(0,255,0),-1)
    show(original=img,**edges(g),Harris=harris,Shi_Tomasi=shi)
