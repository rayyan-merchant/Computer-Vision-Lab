# Task 10: compare three classical segmentation approaches on the same unknown image.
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

if __name__=='__main__':
    img=load(); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    t,otsu=cv2.threshold(g,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    adaptive=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,7)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); color=cv2.inRange(hsv,(18,70,70),(40,255,255))
    show(original=img,otsu=otsu,adaptive=adaptive,HSV=color)
    for name,mask in [('otsu',otsu),('adaptive',adaptive),('HSV',color)]: cv2.imwrite(name+'.png',mask)
    print('Otsu assumes separable intensities; adaptive handles illumination; HSV assumes distinct hue.')
    print('Inspect outputs, record correct/incorrect regions, most influential parameter, and justify the winner. Replace methods if task demands.')
