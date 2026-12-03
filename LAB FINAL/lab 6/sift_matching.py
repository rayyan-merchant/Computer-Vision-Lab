# SIFT features, BF/FLANN matching, Lowe ratio, RANSAC homography, object localization, webcam recognition.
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

sift=cv2.SIFT_create(nfeatures=2000)

def match(reference,scene,ratio=.75,method='BF'):
    a,da=sift.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),None)
    b,db=sift.detectAndCompute(cv2.cvtColor(scene,cv2.COLOR_BGR2GRAY),None)
    if da is None or db is None or len(db)<2: return scene.copy(),None,0,None
    matcher=cv2.BFMatcher(cv2.NORM_L2) if method=='BF' else cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=50))
    good=[p[0] for p in matcher.knnMatch(da,db,k=2) if len(p)==2 and p[0].distance<ratio*p[1].distance]
    H=None; n=0; out=scene.copy(); inlier=None
    if len(good)>=4:
        src=np.float32([a[m.queryIdx].pt for m in good]); dst=np.float32([b[m.trainIdx].pt for m in good])
        H,mask=cv2.findHomography(src,dst,cv2.RANSAC,4.0)
        if H is not None:
            inlier=mask.ravel().tolist(); n=sum(inlier); h,w=reference.shape[:2]
            corners=cv2.perspectiveTransform(np.float32([[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]]),H)[0]
            if n>=8 and n/len(good)>=.35 and np.isfinite(corners).all() and np.max(abs(corners))<1e5 and cv2.isContourConvex(corners.astype(np.float32)):
                cv2.polylines(out,[np.int32(corners)],True,(0,255,0),3)
            else: H=None
    matches=cv2.drawMatches(reference,a,scene,b,good,None,matchesMask=inlier,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return out,H,n,matches

if __name__=='__main__':
    ref=load(); scene=cv2.warpAffine(ref,cv2.getRotationMatrix2D((ref.shape[1]/2,ref.shape[0]/2),12,.85),(ref.shape[1],ref.shape[0])) # EDIT to load target
    VIDEO=None # 0 for webcam, 'video.mp4' for recorded video
    if VIDEO is None:
        out,H,n,vis=match(ref,scene); print('RANSAC inliers:',n,'recognized:',H is not None)
        show(reference=ref,scene=scene,detected=out,**({'matches':vis} if vis is not None else {}))
    else:
        cap=cv2.VideoCapture(VIDEO)
        while cap.isOpened():
            ok,frame=cap.read()
            if not ok: break
            out,H,n,_=match(ref,frame); cv2.putText(out,f'Inliers {n}',(10,25),0,.7,(0,255,0),2); cv2.imshow('SIFT',out)
            if cv2.waitKey(1)&255==ord('q'): break
        cap.release(); cv2.destroyAllWindows()
    # Asset inventory: run match for each reference, retain verified matches by inlier count.
    # Works best on textured, approximately planar rigid objects; similar-looking assets may be indistinguishable.
