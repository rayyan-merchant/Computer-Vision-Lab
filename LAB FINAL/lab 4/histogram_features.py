# HOG, LBP, color histograms, edge direction (HED), intensity gradients (HIG), texture energy/contrast.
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

def gradients(gray):
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0); gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    mag,angle=cv2.cartToPolar(gx,gy,angleInDegrees=True); return mag,angle

def normalized(hist): return hist/(hist.sum()+1e-8)
def hog(gray):
    # 64x128 window; 16x16 blocks, 8x8 stride/cells, 9 bins.
    g=cv2.resize(gray,(64,128)); desc=cv2.HOGDescriptor((64,128),(16,16),(8,8),(8,8),9)
    return desc.compute(g).ravel()

def lbp(gray):
    # 8-neighbor LBP, clockwise from upper left, >= center.
    g=np.pad(gray,1,mode='edge'); h,w=gray.shape; out=np.zeros_like(gray)
    for bit,(dy,dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        out |= ((g[1+dy:1+dy+h,1+dx:1+dx+w]>=gray).astype(np.uint8)<<bit)
    return out,normalized(np.bincount(out.ravel(),minlength=256).astype(float))

def color_hist(img,bins=32):
    return np.concatenate([normalized(cv2.calcHist([img],[c],None,[bins],[0,256]).ravel()) for c in range(3)])

def edge_hist(gray,bins=9,threshold=50):
    mag,angle=gradients(gray); mask=mag>threshold
    # Edge direction histogram uses angles; HOG weights gradients by magnitude.
    return normalized(np.histogram(angle[mask]%180,bins=bins,range=(0,180))[0].astype(float))

def intensity_gradient_hist(gray,bins=32):
    _,angle=gradients(gray); return normalized(np.histogram(angle%180,bins=bins,range=(0,180))[0].astype(float))

def texture(gray,levels=16):
    q=(gray.astype(int)*levels//256); glcm=np.zeros((levels,levels),float)
    np.add.at(glcm,(q[:,:-1].ravel(),q[:,1:].ravel()),1); glcm=normalized(glcm+glcm.T)
    i,j=np.indices(glcm.shape); energy=np.sum(glcm**2); contrast=np.sum((i-j)**2*glcm)
    return energy,contrast,glcm

if __name__=='__main__':
    img=load(); gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    lb,lh=lbp(gray); energy,contrast,glcm=texture(gray)
    features={'HOG':hog(gray),'LBP':lh,'BGR histogram':color_hist(img),'HED':edge_hist(gray),'HIG':intensity_gradient_hist(gray)}
    print('GLCM energy, contrast:',energy,contrast)
    fig,axes=plt.subplots(len(features),1,figsize=(10,10))
    for ax,(name,f) in zip(axes,features.items()): print(name,f.shape); ax.plot(f); ax.set_title(name)
    fig.tight_layout(); fig.savefig('features.png'); plt.show(); show(original=img,LBP=lb,GLCM=glcm)
