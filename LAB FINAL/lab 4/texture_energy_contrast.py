# Manual-specific local texture energy (sum of squares), contrast (std), histograms and material comparison.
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

def texture_features(gray,window=5,bins=32):
    g=gray.astype(np.float32); size=(window,window)
    mean=cv2.blur(g,size); mean_sq=cv2.blur(g*g,size)
    energy=mean_sq*window**2; contrast=np.sqrt(np.maximum(mean_sq-mean**2,0))
    hist_e=np.histogram(energy,bins=bins,range=(0,255**2*window**2+1))[0].astype(float)
    hist_c=np.histogram(contrast,bins=bins,range=(0,128))[0].astype(float)
    return energy,contrast,hist_e/hist_e.sum(),hist_c/hist_c.sum()

if __name__=='__main__':
    g=load(gray=True); energy,contrast,he,hc=texture_features(g)
    show(original=g,energy=energy,contrast=contrast)
    fig,ax=plt.subplots(1,2); ax[0].bar(range(len(he)),he); ax[0].set_title('Energy'); ax[1].bar(range(len(hc)),hc); ax[1].set_title('Contrast'); fig.savefig('texture_histograms.png'); plt.show()
    # Material classification: extract these histograms + LBP for each labeled material image; train SVM on image-level features.
    # Local energy depends on brightness; contrast captures variation, LBP captures local patterns.
