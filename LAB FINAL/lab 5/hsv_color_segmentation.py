# Task 4: isolate a colored object; compare restrictive and wider HSV ranges.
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

def color_mask(img,lower,upper):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv,np.array(lower),np.array(upper))

if __name__=='__main__':
    img=load(); narrow=color_mask(img,[28,230,230],[30,255,255]); wide=color_mask(img,[18,70,70],[40,255,255]) # yellow
    # Red crosses the hue boundary: bitwise_or(mask [0..10], mask [170..179]).
    extracted=cv2.bitwise_and(img,img,mask=wide); cv2.imwrite('color_mask.png',wide)
    show(original=img,restrictive=narrow,final=wide,extracted=extracted)
