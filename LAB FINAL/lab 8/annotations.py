# Dataset inspection, validate bounding boxes, visualize GT, CSV to legacy Keras format, split by image.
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

import pandas as pd

def prepare(csv_file,image_dir):
    df=pd.read_csv(csv_file); print(df.head(),df.cell_type.value_counts(),df.image_names.nunique())
    for name,rows in df.groupby('image_names'):
        img=load(Path(image_dir)/name); h,w=img.shape[:2]; b=rows[['xmin','ymin','xmax','ymax']].to_numpy()
        if not np.isfinite(b).all() or np.any(b[:,2:]<=b[:,:2]) or np.any(b[:,:2]<0) or np.any(b[:,2]>w) or np.any(b[:,3]>h): raise ValueError(f'Invalid boxes: {name}')
    return df

def visualize(df,image_dir,name):
    img=load(Path(image_dir)/name); out=img.copy()
    for _,r in df[df.image_names==name].iterrows():
        x,y,X,Y=map(int,[r.xmin,r.ymin,r.xmax,r.ymax]); cv2.rectangle(out,(x,y),(X,Y),(0,255,0),2); cv2.putText(out,str(r.cell_type),(x,max(15,y)),0,.5,(0,255,0),1)
    show(original=img,ground_truth=out)

if __name__=='__main__':
    sample=Path(__file__).resolve().parents[1]/'samples'; CSV=sample/'annotations.csv'; DIR=sample
    df=prepare(CSV,DIR); visualize(df,DIR,df.image_names.iloc[0]); out=df[['image_names','xmin','ymin','xmax','ymax','cell_type']].copy(); out['image_names']=out.image_names.map(lambda n:str(Path(DIR)/n)); out.to_csv('annotate.txt',header=False,index=False)
    names=df.image_names.unique(); np.random.default_rng(42).shuffle(names); cut=max(1,int(.8*len(names))); df[df.image_names.isin(names[:cut])].to_csv('train_split.csv',index=False); df[df.image_names.isin(names[cut:])].to_csv('val_split.csv',index=False)
    # Legacy manual: git clone https://github.com/kbardool/keras-frcnn.git
    # From repo: python train_frcnn.py -o simple -p annotate.txt ; python test_frcnn.py -p test_images
