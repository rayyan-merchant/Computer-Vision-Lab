# CWT, DWT, inverse transform, wavelet packets, image denoising and sensor anomaly detection.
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

import pywt

def denoise(signal,wavelet='db4',level=3):
    coeff=pywt.wavedec(signal,wavelet,level=level)
    sigma=np.median(np.abs(coeff[-1]))/.6745; threshold=sigma*np.sqrt(2*np.log(len(signal)))
    clean=pywt.waverec([coeff[0]]+[pywt.threshold(c,threshold,'soft') for c in coeff[1:]],wavelet)[:len(signal)]
    return clean

def detect_anomalies(signal,z=4):
    clean=denoise(signal); residual=signal-clean; center=np.median(residual)
    mad=np.median(np.abs(residual-center)); threshold=z*max(1.4826*mad,1e-8)
    return clean,residual,np.flatnonzero(np.abs(residual-center)>threshold)

if __name__=='__main__':
    rng=np.random.default_rng(42); t=np.arange(1000); signal=np.sin(t*.05)+rng.normal(0,.2,len(t)); signal[[200,500,800]]+=4
    # Real sensor CSV: signal=np.loadtxt('sensor.csv',delimiter=',',skiprows=1,usecols=1)
    cwt,freq=pywt.cwt(signal,np.arange(1,64),'morl'); print('CWT shape',cwt.shape)
    packet=pywt.WaveletPacket(signal,'db4',maxlevel=3); print('Packet energies:',[(n.path,float(np.sum(n.data**2))) for n in packet.get_level(3,'freq')])
    clean,residual,idx=detect_anomalies(signal); print('Anomaly indices:',idx)
    fig,ax=plt.subplots(3,1,figsize=(12,8)); ax[0].plot(signal,label='signal'); ax[0].plot(clean,label='denoised'); ax[0].legend(); ax[1].plot(residual); ax[1].scatter(idx,residual[idx],c='r'); ax[2].imshow(abs(cwt),aspect='auto',origin='lower'); fig.tight_layout(); fig.savefig('wavelet_signal.png'); plt.show()
    g=load(gray=True).astype(float); LL,(LH,HL,HH)=pywt.dwt2(g,'haar'); reconstructed=pywt.idwt2((LL,(LH,HL,HH)),'haar')[:g.shape[0],:g.shape[1]]
    print('Reconstruction MSE:',np.mean((g-reconstructed)**2))
    coeff=pywt.wavedec2(g,'db2',level=2); sigma=np.median(abs(coeff[-1][-1]))/.6745; th=sigma*np.sqrt(2*np.log(g.size)); cleanimg=pywt.waverec2([coeff[0]]+[tuple(pywt.threshold(c,th,'soft') for c in band) for band in coeff[1:]],'db2')[:g.shape[0],:g.shape[1]]
    show(original=g,LL=LL,LH=LH,HL=HL,HH=HH,reconstructed=reconstructed,denoised=cleanimg)
