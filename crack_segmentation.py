
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from PIL import Image, ImageOps
import cv2
from skimage.morphology import skeletonize

MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)

def tensor_image(a):
    x=(np.asarray(a,dtype=np.float32)/255.-MEAN)/STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))

def conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
class CrackUNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.enc=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.enc.fc=nn.Identity()
        self.d3=conv(512+256,128); self.d2=conv(128+128,64)
        self.d1=conv(64+64,48); self.d0=conv(48+64,32)
        self.head=nn.Sequential(conv(32,16),nn.Conv2d(16,1,1))
    def forward(self,x):
        size=x.shape[-2:]
        e0=self.enc.relu(self.enc.bn1(self.enc.conv1(x)))
        e1=self.enc.layer1(self.enc.maxpool(e0));e2=self.enc.layer2(e1)
        e3=self.enc.layer3(e2);e4=self.enc.layer4(e3)
        def up(a,b):return F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False)
        d3=self.d3(torch.cat([up(e4,e3),e3],1))
        d2=self.d2(torch.cat([up(d3,e2),e2],1))
        d1=self.d1(torch.cat([up(d2,e1),e1],1))
        d0=self.d0(torch.cat([up(d1,e0),e0],1))
        return self.head(F.interpolate(d0,size=size,mode='bilinear',align_corners=False))

@torch.inference_mode()
def probability_map(model,image,device='cpu',tile=320,stride=224,batch=4):
    # Orijinal piksel koordinatları korunur; yalnızca yansıma/kenar dolgusu.
    if isinstance(image,Image.Image):image=np.asarray(image.convert('RGB'))
    image=np.asarray(image,dtype=np.uint8)
    h,w=image.shape[:2]
    a=np.pad(image,((0,max(0,tile-h)),(0,max(0,tile-w)),(0,0)),mode='edge')
    H,W=a.shape[:2]
    def starts(n): return sorted(set(range(0,n-tile+1,stride))|{n-tile})
    boxes=[(y,x) for y in starts(H) for x in starts(W)]
    total=np.zeros((H,W),np.float32); weights=np.zeros_like(total)
    win=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),.05).astype(np.float32)
    model.eval()
    for i in range(0,len(boxes),batch):
        b=boxes[i:i+batch]
        x=torch.stack([tensor_image(a[y:y+tile,z:z+tile]) for y,z in b]).to(device)
        p=torch.sigmoid(model(x))[:,0].cpu().numpy()
        for (y,z),v in zip(b,p):
            total[y:y+tile,z:z+tile]+=v*win
            weights[y:y+tile,z:z+tile]+=win
    return (total/weights)[:h,:w]

def load_model(folder,device='cpu'):
    folder=Path(folder)
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    net=CrackUNet()
    net.load_state_dict(torch.load(folder/'crack_unet_resnet18.pth',map_location='cpu',weights_only=True))
    return net.eval().to(device),meta

def width_stats(mask,mm_per_px=None):
    # Deneysel yerel genişlik: iskelet üzerindeki uzaklık dönüşümünün iki katı.
    # Dallanma/örtüşme/maske hataları ve 1-2 piksel çatlaklar ölçümü bozabilir.
    mask=np.asarray(mask)>0
    if mm_per_px is not None and (not np.isfinite(mm_per_px) or mm_per_px<=0):
        raise ValueError('Ölçek pozitif olmalı')
    # Görüntü sınırını sıfırla doldur: distanceTransform tümü beyaz maskede taşmasın.
    padded=np.pad(mask.astype(np.uint8),1)
    dist=cv2.distanceTransform(padded,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    sk=skeletonize(mask)
    # Dallanma noktalarını ve görüntü sınırına değen ölçümleri dışarıda bırak.
    n=cv2.filter2D(sk.astype(np.uint8),-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-sk.astype(np.uint8)
    ok=sk & (n<=2) & (dist>0)
    yy,xx=np.indices(mask.shape)
    edge=np.minimum(np.minimum(yy,xx),np.minimum(mask.shape[0]-1-yy,mask.shape[1]-1-xx))
    ok &= edge>dist
    widths=2*dist[ok]
    res={'skeleton_samples':int(len(widths)), 'median_px':None,'p95_px':None,'max_px':None,
         'median_mm':None,'p95_mm':None,'max_mm':None}
    if len(widths):
        for name,value in [('median',np.median(widths)),('p95',np.percentile(widths,95)),('max',np.max(widths))]:
            res[name+'_px']=float(value)
            if mm_per_px is not None:res[name+'_mm']=float(value*mm_per_px)
    return res,sk
