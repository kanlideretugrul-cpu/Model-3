
import json
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms

def load_model(folder, device='cpu'):
    folder=Path(folder)
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    model=models.mobilenet_v2(weights=None)
    model.classifier[1]=nn.Linear(model.last_channel,1)
    model.load_state_dict(torch.load(folder/'crack_mobilenetv2.pth',map_location='cpu',weights_only=True))
    model.eval().to(device)
    tf=transforms.Compose([transforms.Resize((meta['image_size'],meta['image_size'])),
                           transforms.ToTensor(),transforms.Normalize(meta['mean'],meta['std'])])
    return model,tf,meta

@torch.inference_mode()
def predict_tiles(image, folder, model=None, device='cpu', stride=128):
    # Patch düzeyinde skor; segmentasyon veya milimetre ölçümü DEĞİLDİR.
    if model is None:
        model=load_model(folder,device)
    net,tf,meta=model
    image=image.convert('RGB')
    w,h=image.size
    n=meta['image_size']
    def starts(length):
        end=max(0,length-n)
        return sorted(set(range(0,end+1,stride))|{end})
    boxes=[(x,y,min(x+n,w),min(y+n,h)) for y in starts(h) for x in starts(w)]
    result=[]
    for i in range(0,len(boxes),32):
        chunk=boxes[i:i+32]
        batch=torch.stack([tf(image.crop(b)) for b in chunk]).to(device)
        scores=torch.sigmoid(net(batch).flatten()).cpu().tolist()
        result.extend(dict(box=b,crack_score=s,crack_candidate=s>=meta['threshold']) for b,s in zip(chunk,scores))
    return result
