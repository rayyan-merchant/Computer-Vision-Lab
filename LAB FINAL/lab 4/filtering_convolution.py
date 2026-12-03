# Mean/Gaussian/median/bilateral/sharpen/Gabor filters, manual valid/same/stride convolution and correlation.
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

def convolution(gray,kernel,padding=0,stride=1,flip=True):
    # True convolution flips the kernel. OpenCV filter2D is correlation.
    k=np.asarray(kernel,float); k=k[::-1,::-1] if flip else k
    g=np.pad(gray.astype(float),padding,mode='constant'); kh,kw=k.shape
    windows=np.lib.stride_tricks.sliding_window_view(g,(kh,kw))[::stride,::stride]
    return np.einsum('ijab,ab->ij',windows,k)

if __name__=='__main__':
    g=load(gray=True); k=np.array([[1,0,-1],[2,0,-2],[1,0,-1]],np.float32)
    valid=convolution(g,k); same=convolution(g,k,padding=1); stride2=convolution(g,k,stride=2)
    print('Shapes:',g.shape,valid.shape,same.shape,stride2.shape)
    sharp=cv2.filter2D(g,-1,np.array([[0,-1,0],[-1,5,-1],[0,-1,0]],np.float32))
    gabor=cv2.getGaborKernel((21,21),4,np.pi/4,10,.5,0,ktype=cv2.CV_32F)
    show(original=g,mean=cv2.blur(g,(5,5)),gaussian=cv2.GaussianBlur(g,(5,5),0),median=cv2.medianBlur(g,5),bilateral=cv2.bilateralFilter(g,9,75,75),sharpen=sharp,gabor=cv2.filter2D(g,cv2.CV_32F,gabor),valid=valid,same=same,stride2=stride2)
