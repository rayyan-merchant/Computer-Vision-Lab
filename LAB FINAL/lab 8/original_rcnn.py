# Original-style R-CNN: Selective Search -> individual CNN crops -> SVM -> bbox regression -> NMS.
# Frozen ResNet18 features rather than paper-exact AlexNet fine-tuning. Scores are SVM margins, not probabilities.
import cv2
import numpy as np
import pandas as pd
import torch
import joblib
from pathlib import Path
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge
from selective_search import proposals, iou, nms, load, show

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
weights = ResNet18_Weights.DEFAULT

def encoder():
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    return net.eval().to(DEVICE)

def extract(net, img, boxes, batch=32):
    transform = weights.transforms()
    features = []
    with torch.inference_mode():
        for i in range(0,len(boxes),batch):
            crops = []
            for x,y,X,Y in boxes[i:i+batch].astype(int):
                crop = cv2.cvtColor(img[y:Y,x:X],cv2.COLOR_BGR2RGB)
                crops.append(transform(Image.fromarray(crop).resize((224,224))))
            features.append(net(torch.stack(crops).to(DEVICE)).cpu().numpy())
    return np.concatenate(features)

def encode(box,gt):
    bwh=box[2:]-box[:2]; gwh=gt[2:]-gt[:2]
    return np.r_[((gt[:2]+gwh/2)-(box[:2]+bwh/2))/bwh,np.log(gwh/bwh)]

def decode(box,d):
    wh=box[2:]-box[:2]; c=box[:2]+wh/2+d[:2]*wh
    wh=wh*np.exp(np.clip(d[2:],-3,3)); return np.r_[c-wh/2,c+wh/2]

def train(net,csv_file,folder,limit=400):
    df=pd.read_csv(csv_file); X=[]; Y=[]; D=[]; rng=np.random.default_rng(42)
    for name,rows in df.groupby('image_names'):
        img=load(Path(folder)/name); gt=rows[['xmin','ymin','xmax','ymax']].to_numpy(dtype=np.float32); cls=rows.cell_type.to_numpy()
        boxes=np.vstack([gt,proposals(img,limit)])
        overlaps=np.stack([iou(b,gt) for b in boxes]); best=overlaps.argmax(1); score=overlaps.max(1)
        pos=np.flatnonzero(score>=.5); neg=np.flatnonzero(score<.3)
        neg=rng.choice(neg,min(len(neg),max(20,3*len(pos))),replace=False); ids=np.r_[pos,neg]
        X.extend(extract(net,img,boxes[ids]))
        Y.extend([str(cls[best[i]]) if score[i]>=.5 else '__background__' for i in ids])
        D.extend([encode(boxes[i],gt[best[i]]) if score[i]>=.5 else np.zeros(4) for i in ids])
    X=np.asarray(X); Y=np.asarray(Y); D=np.asarray(D); models={}
    for label in sorted(set(Y)-{'__background__'}):
        mask=Y==label
        if not (~mask).any(): raise ValueError('Need negative examples')
        svm=LinearSVC(class_weight='balanced',max_iter=5000).fit(X,mask)
        reg=Ridge(alpha=1).fit(X[mask],D[mask]); models[label]=(svm,reg)
    joblib.dump(models,'rcnn_svm.joblib'); return models

def detect(net,models,img,threshold=0,limit=400):
    boxes=proposals(img,limit); out=img.copy(); h,w=img.shape[:2]
    if len(boxes)==0: return out
    X=extract(net,img,boxes)
    for label,(svm,reg) in models.items():
        scores=svm.decision_function(X); ids=np.flatnonzero(scores>threshold)
        if not len(ids): continue
        refined=np.array([decode(b,d) for b,d in zip(boxes[ids],reg.predict(X[ids]))]); refined[:,[0,2]]=np.clip(refined[:,[0,2]],0,w-1); refined[:,[1,3]]=np.clip(refined[:,[1,3]],0,h-1)
        for k in nms(refined,scores[ids],.4):
            x,y,X2,Y2=refined[k].astype(int); cv2.rectangle(out,(x,y),(X2,Y2),(0,255,0),2); cv2.putText(out,f'{label} {scores[ids[k]]:.2f}',(x,max(y,15)),0,.5,(0,255,0),1)
    return out

if __name__=='__main__':
    MODE='train' # or 'predict'; replace synthetic data with your actual annotated dataset
    sample=Path(__file__).resolve().parents[1]/'samples'; net=encoder()
    models=train(net,sample/'annotations.csv',sample) if MODE=='train' else joblib.load('rcnn_svm.joblib')
    img=load(); result=detect(net,models,img); show(original=img,detected=result); cv2.imwrite('rcnn.png',result)
    # Evaluate on held-out images. Never load joblib models from untrusted sources.
