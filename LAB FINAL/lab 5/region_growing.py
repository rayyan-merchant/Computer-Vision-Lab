# Task 6: seeded connected region growing, two seeds and three intensity thresholds.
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

from collections import deque

def region_grow(gray,seed,threshold=15,connectivity=4):
    x,y=seed; h,w=gray.shape
    if not (0<=x<w and 0<=y<h): raise ValueError('Seed outside image')
    ref=int(gray[y,x]); mask=np.zeros_like(gray); visited=np.zeros_like(gray,bool)
    queue=deque([(x,y)]); visited[y,x]=True
    offsets=[(1,0),(-1,0),(0,1),(0,-1)]
    if connectivity==8: offsets += [(1,1),(-1,1),(1,-1),(-1,-1)]
    while queue:
        x,y=queue.popleft()
        if abs(int(gray[y,x])-ref)>threshold: continue
        mask[y,x]=255
        for dx,dy in offsets:
            nx,ny=x+dx,y+dy
            if 0<=nx<w and 0<=ny<h and not visited[ny,nx]:
                visited[ny,nx]=True; queue.append((nx,ny))
    return mask

if __name__=='__main__':
    g=load(gray=True); h,w=g.shape; seeds=[(w//4,h//3),(w//2,h//2)] # EDIT x,y
    out={'original':g}
    for seed in seeds:
        for t in [8,20,40]: out[f'{seed}, T={t}']=region_grow(g,seed,t)
    show(**out); cv2.imwrite('region.png',out[f'{seeds[0]}, T=20'])
