# Fast R-CNN core: shared CNN feature map, external RoIs, RoI pooling/align and two heads (educational forward demo).
# Run this file independently; modify parameters in the main block.

import torch
from torch import nn
from torchvision.ops import roi_pool,roi_align

class FastRCNNHead(nn.Module):
    def __init__(self,num_classes=4):
        super().__init__()
        self.backbone=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.fc=nn.Sequential(nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU())
        self.cls=nn.Linear(128,num_classes); self.reg=nn.Linear(128,num_classes*4)
    def forward(self,images,rois):
        features=self.backbone(images) # shared stride 4
        pooled=roi_pool(features,rois,(7,7),spatial_scale=.25)
        z=self.fc(pooled); return self.cls(z),self.reg(z)

if __name__=='__main__':
    x=torch.rand(1,3,128,128); rois=[torch.tensor([[10.,10.,70.,80.],[30.,20.,100.,100.]])]
    model=FastRCNNHead(); logits,offsets=model(x,rois); print('class logits',logits.shape,'box deltas',offsets.shape)
    f=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4); b=[torch.tensor([[0.,0.,3.,3.]])]; print('RoI pool:',roi_pool(f,b,(2,2),1)); print('RoI align:',roi_align(f,b,(2,2),1))
    # Random weights: NOT a trained detector. Supply Selective Search proposals and matched labels/targets to train.
