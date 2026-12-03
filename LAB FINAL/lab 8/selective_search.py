# R-CNN region proposals: Selective Search, draw RoIs, calculate IoU and NMS.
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

def proposals(img,limit=2000,quality=False):
    if not hasattr(cv2,'ximgproc'): raise RuntimeError('Install opencv-contrib-python (not headless for GUI)')
    ss=cv2.ximgproc.segmentation.createSelectiveSearchSegmentation(); ss.setBaseImage(img)
    if quality: ss.switchToSelectiveSearchQuality()
    else: ss.switchToSelectiveSearchFast()
    rects=np.asarray(ss.process()[:limit],dtype=np.float32).reshape(-1,4)
    rects[:,2:]+=rects[:,:2]; return rects # xyxy

def iou(box,boxes):
    boxes=np.asarray(boxes); lo=np.maximum(box[:2],boxes[:,:2]); hi=np.minimum(box[2:],boxes[:,2:]); inter=np.prod(np.maximum(hi-lo,0),axis=1)
    a=np.prod(np.maximum(box[2:]-box[:2],0)); b=np.prod(np.maximum(boxes[:,2:]-boxes[:,:2],0),axis=1)
    return inter/np.maximum(a+b-inter,1e-8)

def nms(boxes,scores,threshold=.5):
    order=np.argsort(scores)[::-1]; keep=[]
    while len(order):
        i=order[0]; keep.append(i); order=order[1:]; order=order[iou(boxes[i],boxes[order])<=threshold]
    return keep

if __name__=='__main__':
    img=load(); boxes=proposals(img); print('Proposals:',len(boxes)); out=img.copy()
    for x1,y1,x2,y2 in boxes[:50].astype(int): cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,0),1)
    show(original=img,proposals=out)
