# Hough standard/probabilistic lines, lane ROI, Hough circles and coin count.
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

def lines(img,roi=None):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); e=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),50,150)
    if roi is not None:
        mask=np.zeros_like(e); cv2.fillPoly(mask,[np.int32(roi)],255); e=cv2.bitwise_and(e,mask)
    out=img.copy(); segments=cv2.HoughLinesP(e,1,np.pi/180,45,minLineLength=35,maxLineGap=15)
    if segments is not None:
        for x1,y1,x2,y2 in segments[:,0]: cv2.line(out,(x1,y1),(x2,y2),(0,255,0),2)
    return out,e,segments

def standard_lines(img):
    e=cv2.Canny(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),50,150); out=img.copy()
    detected=cv2.HoughLines(e,1,np.pi/180,100)
    if detected is not None:
        for rho,theta in detected[:,0]:
            a,b=np.cos(theta),np.sin(theta); x,y=a*rho,b*rho
            cv2.line(out,(int(x-1000*b),int(y+1000*a)),(int(x+1000*b),int(y-1000*a)),(0,0,255),1)
    return out

def coins(img,min_radius=15,max_radius=70):
    g=cv2.medianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),5); out=img.copy()
    circles=cv2.HoughCircles(g,cv2.HOUGH_GRADIENT,1.2,35,param1=100,param2=25,minRadius=min_radius,maxRadius=max_radius)
    n=0
    if circles is not None:
        for x,y,r in np.round(circles[0]).astype(int):
            cv2.circle(out,(x,y),r,(0,255,0),2); cv2.circle(out,(x,y),2,(0,0,255),-1); n+=1
    return out,n

if __name__=='__main__':
    img=load(); h,w=img.shape[:2]; lane_roi=[(0,h-1),(int(.4*w),int(.5*h)),(int(.6*w),int(.5*h)),(w-1,h-1)]
    result,e,_=lines(img); lane,_,_=lines(img,lane_roi)
    coin_img=load(Path(__file__).resolve().parents[1]/'samples'/'coins.png'); detected,n=coins(coin_img); print('Coins:',n)
    show(original=img,edges=e,standard=standard_lines(img),probabilistic=result,lanes=lane,coins=detected)
    # Lane task: use road image; filter segments by slope and position to reject horizontal clutter.
