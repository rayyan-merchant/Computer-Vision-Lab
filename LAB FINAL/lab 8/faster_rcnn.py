# Pretrained Faster R-CNN image/video inference, custom CSV dataset, transfer learning and save/load.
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

import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import fasterrcnn_resnet50_fpn,FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class CustomDataset(Dataset):
    def __init__(self,csv,folder,classes):
        self.df=pd.read_csv(csv); self.folder=Path(folder); self.names=self.df.image_names.unique(); self.classes=classes
    def __len__(self): return len(self.names)
    def __getitem__(self,i):
        name=self.names[i]; img=Image.open(self.folder/name).convert('RGB'); rows=self.df[self.df.image_names==name]
        boxes=torch.as_tensor(rows[['xmin','ymin','xmax','ymax']].values,dtype=torch.float32)
        labels=torch.as_tensor(rows.cell_type.map(self.classes).values,dtype=torch.int64)
        return to_tensor(img),dict(boxes=boxes,labels=labels)

def build(classes=None,pretrained=True):
    weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model=fasterrcnn_resnet50_fpn(weights=weights,weights_backbone=None,min_size=480,max_size=800)
    if classes is not None:
        model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,len(classes)+1)
    return model.to(DEVICE)

def train(model,dataset,epochs=5):
    loader=DataLoader(dataset,batch_size=2,shuffle=True,collate_fn=lambda b:tuple(zip(*b)),num_workers=0)
    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.005,momentum=.9,weight_decay=.0005)
    for epoch in range(epochs):
        model.train(); total=0
        for imgs,targets in loader:
            imgs=[x.to(DEVICE) for x in imgs]; targets=[{k:v.to(DEVICE) for k,v in t.items()} for t in targets]
            losses=model(imgs,targets); loss=sum(losses.values()); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()
        print('Epoch',epoch+1,'loss',total/len(loader))
    torch.save(model.state_dict(),'custom_frcnn.pth')

def detect(model,img,names,threshold=.5):
    model.eval(); x=to_tensor(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).to(DEVICE)
    with torch.inference_mode(): pred=model([x])[0]
    out=img.copy(); count=0
    for b,l,s in zip(pred['boxes'].cpu(),pred['labels'].cpu(),pred['scores'].cpu()):
        if s.item()<threshold: continue
        x,y,X,Y=map(int,b.tolist()); label=names[int(l)]; count+=1
        cv2.rectangle(out,(x,y),(X,Y),(0,255,0),2); cv2.putText(out,f'{label} {s:.2f}',(x,max(y-5,15)),0,.5,(0,255,0),2)
    return out,count

if __name__=='__main__':
    MODE='pretrained' # pretrained / train / custom / video
    CLASSES={'square':1,'circle':2} # EDIT: IDs consecutive starting at 1; 0 background
    sample=Path(__file__).resolve().parents[1]/'samples'; CSV=sample/'annotations.csv'; DIR=sample; SOURCE=0
    if MODE=='train':
        model=build(CLASSES); train(model,CustomDataset(CSV,DIR,CLASSES)); names={v:k for k,v in CLASSES.items()}
    elif MODE=='custom':
        model=build(CLASSES,False); model.load_state_dict(torch.load('custom_frcnn.pth',map_location=DEVICE)); names={v:k for k,v in CLASSES.items()}
    else: model=build(); names=FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta['categories']
    if MODE=='video':
        cap=cv2.VideoCapture(SOURCE)
        while cap.isOpened():
            ok,frame=cap.read()
            if not ok: break
            out,count=detect(model,frame,names); cv2.imshow('Faster R-CNN',out)
            if cv2.waitKey(1)&255==ord('q'): break
        cap.release(); cv2.destroyAllWindows()
    else:
        img=load(); out,count=detect(model,img,names); print('detections:',count); show(original=img,detected=out); cv2.imwrite('detections.png',out)
    # Pretrained weights need to be cached before offline exam. Synthetic samples are only a format demo, not a useful training dataset.
