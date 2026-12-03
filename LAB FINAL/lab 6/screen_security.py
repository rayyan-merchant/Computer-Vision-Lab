# Screen boundaries using Hough lines and quadrilateral verification; zone intrusion from new boundaries.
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

def screen_boxes(img,min_area=1500):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); edges=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),40,130)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,30,minLineLength=35,maxLineGap=15)
    line_mask=np.zeros_like(g)
    if lines is not None:
        for x,y,X,Y in lines[:,0]:
            if abs(Y-y)<.2*max(1,abs(X-x)) or abs(X-x)<.2*max(1,abs(Y-y)): cv2.line(line_mask,(x,y),(X,Y),255,2)
    closed=cv2.morphologyEx(line_mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=img.copy(); boxes=[]
    for c in contours:
        p=cv2.approxPolyDP(c,.04*cv2.arcLength(c,True),True); x,y,w,h=cv2.boundingRect(c)
        if len(p)==4 and cv2.contourArea(c)>min_area and 1.1<w/max(h,1)<3.5:
            bright=g[y+h//5:y+4*h//5,x+w//5:x+4*w//5].mean(); state='ON?' if bright>45 else 'OFF?'
            boxes.append((x,y,w,h)); cv2.rectangle(out,(x,y),(x+w,y+h),(0,255,0),2); cv2.putText(out,state,(x,y),0,.6,(0,255,0),2)
    return out,boxes,edges,line_mask

def intrusion(frame,baseline,zone,min_area=500):
    # Fixed camera, empty/authorized baseline. Detect change, NOT identity/authorization.
    g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); b=cv2.cvtColor(baseline,cv2.COLOR_BGR2GRAY)
    diff=cv2.absdiff(g,b); change=cv2.threshold(diff,25,255,cv2.THRESH_BINARY)[1]
    x,y,w,h=zone; mask=np.zeros_like(change); mask[y:y+h,x:x+w]=255; change=cv2.bitwise_and(change,mask)
    change=cv2.morphologyEx(change,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); edge=cv2.Canny(change,50,150)
    cs,_=cv2.findContours(change,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); out=frame.copy(); alarm=False
    cv2.rectangle(out,(x,y),(x+w,y+h),(255,0,0),2)
    for c in cs:
        if cv2.contourArea(c)<min_area: continue
        alarm=True; cv2.drawContours(out,[c],-1,(0,0,255),2)
    if alarm: cv2.putText(out,'ALARM: zone change',(10,30),0,.7,(0,0,255),2)
    return out,alarm,edge

if __name__=='__main__':
    img=load(); out,boxes,e,lines=screen_boxes(img); print('Screen candidates:',len(boxes)); show(original=img,edges=e,Hough=lines,screens=out)
    VIDEO=None # set 0 for live security; first frame must be empty/authorized reference
    if VIDEO is not None:
        cap=cv2.VideoCapture(VIDEO); ok,baseline=cap.read()
        if not ok: raise RuntimeError('Cannot read baseline')
        h,w=baseline.shape[:2]; zone=(w//4,h//4,w//2,h//2)
        while True:
            ok,frame=cap.read()
            if not ok: break
            out,alarm,edge=intrusion(frame,baseline,zone); cv2.imshow('Security',out)
            if cv2.waitKey(1)&255==ord('q'): break
        cap.release(); cv2.destroyAllWindows()
    # Missing screen: compare detected boxes against known expected locations, not count alone.
    # Brightness is only a heuristic: dark content, reflections, and changing lighting can mislead.
