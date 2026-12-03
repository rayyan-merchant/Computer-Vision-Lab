# Task 9: K-means color clustering with K=2,4,6; optional spatial features.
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

def segment(img,k=4,spatial_weight=0):
    h,w=img.shape[:2]; pixels=img.reshape(-1,3).astype(np.float32); features=pixels
    if spatial_weight:
        y,x=np.indices((h,w)); features=np.column_stack([pixels,spatial_weight*x.ravel()/w,spatial_weight*y.ravel()/h]).astype(np.float32)
    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,.2)
    cv2.setRNGSeed(42); compact,labels,centers=cv2.kmeans(features,k,None,criteria,5,cv2.KMEANS_PP_CENTERS)
    result=np.uint8(np.clip(centers[:,:3],0,255))[labels.ravel()].reshape(img.shape)
    return result,labels.reshape(h,w),compact

if __name__=='__main__':
    img=load(); out={'original':img}
    for k in [2,4,6]:
        result,labels,compact=segment(img,k); out[f'K={k}']=result; print(k,'pixel counts:',np.bincount(labels.ravel()),'compactness:',compact)
    show(**out); cv2.imwrite('kmeans.png',out['K=4'])
