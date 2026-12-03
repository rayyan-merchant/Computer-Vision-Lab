# 2D transformations, homogeneous coordinates, 3D rotation/translation/scale and cube visualization.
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

def transform3d(points,angles=(20,35,15),shift=(2,1,0),scale=1.2):
    a,b,c=np.deg2rad(angles); Rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    Ry=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]])
    Rz=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
    M=np.eye(4); M[:3,:3]=scale*(Rz@Ry@Rx); M[:3,3]=shift
    return (np.c_[points,np.ones(len(points))]@M.T)[:,:3],M

if __name__=='__main__':
    img=load(); h,w=img.shape[:2]
    translation=np.float32([[1,0,40],[0,1,25]]); rotation=cv2.getRotationMatrix2D((w/2,h/2),30,1)
    shear=np.float32([[1,.3,0],[0,1,0]]); affine=cv2.getAffineTransform(np.float32([[0,0],[w-1,0],[0,h-1]]),np.float32([[10,10],[w-20,30],[30,h-20]]))
    show(original=img,translation=cv2.warpAffine(img,translation,(w,h)),rotation=cv2.warpAffine(img,rotation,(w,h)),scale=cv2.resize(img,None,fx=.7,fy=.7),shear=cv2.warpAffine(img,shear,(int(w+.3*h),h)),affine=cv2.warpAffine(img,affine,(w,h)))
    print('Homogeneous point:',np.vstack([translation,[0,0,1]])@np.array([10,20,1]))
    p=np.array([[x,y,z] for x in [0,1] for y in [0,1] for z in [0,1]],float); q,M=transform3d(p); print(M)
    fig=plt.figure(); ax=fig.add_subplot(111,projection='3d')
    for pts,color,label in [(p,'blue','original'),(q,'red','transformed')]:
        ax.scatter(*pts.T,c=color,label=label)
        for i in range(8):
            for j in range(i+1,8):
                if np.sum(abs(p[i]-p[j]))==1: ax.plot(*pts[[i,j]].T,c=color)
    ax.set_box_aspect((1,1,1)); ax.legend(); fig.savefig('cube.png'); plt.show()
