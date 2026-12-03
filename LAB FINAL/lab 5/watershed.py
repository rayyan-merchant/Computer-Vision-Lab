# Tasks 7–8: marker watershed for touching coins; four distance thresholds and counts.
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

def watershed(img,fraction=.5,dark=False):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); blur=cv2.GaussianBlur(gray,(5,5),0)
    mode=cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    _,binary=cv2.threshold(blur,0,255,mode|cv2.THRESH_OTSU)
    k=np.ones((3,3),np.uint8); opening=cv2.morphologyEx(binary,cv2.MORPH_OPEN,k,iterations=2)
    bg=cv2.dilate(opening,k,iterations=3); dist=cv2.distanceTransform(opening,cv2.DIST_L2,5)
    _,fg=cv2.threshold(dist,fraction*dist.max(),255,0); fg=fg.astype(np.uint8)
    unknown=cv2.subtract(bg,fg); n,markers=cv2.connectedComponents(fg); markers=markers+1; markers[unknown==255]=0
    labels=cv2.watershed(img.copy(),markers); result=img.copy(); result[labels==-1]=(0,0,255)
    count=len(np.unique(labels[labels>1])); return dict(threshold=binary,opening=opening,sure_background=bg,distance=dist,sure_foreground=fg,unknown=unknown,final=result),n-1,count

if __name__=='__main__':
    img=load(Path(__file__).resolve().parents[1]/'samples'/'coins.png'); out={'original':img}
    for t in [.3,.45,.6,.75]:
        stages,markers,count=watershed(img,t); print('fraction, markers, regions:',t,markers,count); out[str(t)]=stages['final']
        if t==.6: show(original=img,**stages); cv2.imwrite('watershed.png',stages['final'])
    show(**out)
