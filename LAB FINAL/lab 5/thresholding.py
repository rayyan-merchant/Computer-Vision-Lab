# Tasks 1–3: global, adaptive mean/Gaussian, Otsu, histogram, parameter sweeps for uneven lighting.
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
    IMAGE=Path(__file__).resolve().parents[1]/'samples'/'document.png' # EDIT
    g=load(IMAGE,True); mode=cv2.THRESH_BINARY_INV # white foreground for dark text
    out={'original':g}
    for t in [80,120,160]: out[f'global {t}']=cv2.threshold(g,t,255,mode)[1]
    out['adaptive']=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,mode,31,7)
    show(**out)
    out={'original':g}
    for method,name in [(cv2.ADAPTIVE_THRESH_MEAN_C,'mean'),(cv2.ADAPTIVE_THRESH_GAUSSIAN_C,'gaussian')]:
        for block in [11,31,51]:
            for C in [2,7,12]: out[f'{name} b{block} C{C}']=cv2.adaptiveThreshold(g,255,method,mode,block,C)
    show(**out)
    adjusted=cv2.convertScaleAbs(g,alpha=1.2,beta=10)
    t,m=cv2.threshold(g,0,255,mode|cv2.THRESH_OTSU); t2,m2=cv2.threshold(adjusted,0,255,mode|cv2.THRESH_OTSU)
    print('Otsu thresholds:',t,t2); plt.hist(g.ravel(),256,[0,256]); plt.axvline(t); plt.savefig('histogram.png'); plt.show()
    show(original=g,otsu=m,contrast_adjusted=adjusted,adjusted_otsu=m2); cv2.imwrite('final_mask.png',m)
    # Smaller block: follows noise; larger: behaves more globally. Higher C reduces white pixels in INV mode.
