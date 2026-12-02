
"""CE491 experimental crack analysis. No automatic safety decisions."""
import io, json, hashlib, tempfile, shutil, threading
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from engine import MODEL, hybrid_grade, parse_optional_width
import crack_inference as sd
import crack_segmentation as seg

MAX_SIDE=1600
def checked_weight(folder,name,target):
    path=folder/name
    pieces=[path] if path.is_file() else sorted(folder.glob(name+'.part*'))
    if not pieces: raise FileNotFoundError(f'Ağırlık bulunamadı: {folder.name}/{name}')
    if not path.is_file() and [p.name for p in pieces]!=[f'{name}.part{i:03}' for i in range(len(pieces))]:
        raise RuntimeError('Ağırlık parçaları eksik veya sırasız.')
    h=hashlib.sha256()
    with target.open('wb') as out:
        for p in pieces:
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1024*1024),b''):
                    h.update(b);out.write(b)
    if h.hexdigest()!=(folder/'weight_sha256.txt').read_text().strip():
        raise RuntimeError(f'{folder.name}: ağırlık bütünlüğü doğrulanamadı.')

def reference_scale(mm,px):
    m=parse_optional_width(mm); p=parse_optional_width(px)
    if m is None and p is None: return None
    if m is None or p is None or m<=0 or p<=0: raise ValueError('Referans mm ve piksel değerleri birlikte pozitif girilmeli.')
    return m/p

class CrackEngine:
    def __init__(self):
        torch.set_num_threads(2)
        self.lock=threading.RLock()
        with tempfile.TemporaryDirectory() as td:
            for folder,name,loader,attr in [
                ('sdnet','crack_mobilenetv2.pth',sd.load_model,'sdnet'),
                ('deepcrack','crack_unet_resnet18.pth',seg.load_model,'segment')]:
                source=MODEL/folder
                tmp=Path(td)/folder;tmp.mkdir()
                shutil.copy2(source/'metadata.json',tmp/'metadata.json')
                checked_weight(source,name,tmp/name)
                setattr(self,attr,loader(tmp,device='cpu'))

    def analyze(self,data,scale=None,visuals=False):
        with Image.open(io.BytesIO(data)) as im:
            image=ImageOps.exif_transpose(im).convert('RGB')
        original=image.size
        resized=max(original)>MAX_SIDE
        if resized:image.thumbnail((MAX_SIDE,MAX_SIDE),Image.Resampling.LANCZOS)
        with self.lock, torch.inference_mode():
            # Neither detector gates the other: missed SDNET cracks must not prevent segmentation.
            tiles=sd.predict_tiles(image,MODEL/'sdnet',model=self.sdnet,device='cpu',stride=128)
            net,meta=self.segment
            p=seg.probability_map(net,image,'cpu',meta['tile'],meta['stride'],batch=4)
        mask=p>=meta['threshold']
        # No physical measurement for downsampled overview images.
        st,_=seg.width_stats(mask,None if resized else scale)
        fraction=float(mask.mean())
        positive=sum(t['crack_candidate'] for t in tiles)
        # Conservative quality screen, NOT a validated uncertainty estimate.
        usable=(not resized and scale is not None and st['skeleton_samples']>=10
                and st['p95_px'] is not None and st['p95_px']>3 and 0<fraction<.25)
        summary=dict(sdnet_max_score=float(max(t['crack_score'] for t in tiles)),
                     sdnet_pozitif_yama=int(positive),sdnet_yama_sayisi=len(tiles),
                     sdnet_catlak_adayi=bool(positive),maske_piksel_orani=fraction,
                     segment_catlak_adayi=bool(mask.any()),yeniden_boyutlandirildi=resized,
                     analiz_boyutu=f'{image.width}x{image.height}',orijinal_boyut=f'{original[0]}x{original[1]}',
                     olcek_mm_px=scale,olcum_adayi_uygun=bool(usable),**st)
        # A physically scaled maximum is an experimental estimate, not a certified measurement.
        summary['otomatik_aday_mm']=st['max_mm'] if usable else None
        if visuals:
            a=np.array(image); overlay=a.copy()
            overlay[mask]=(.45*a[mask]+.55*np.array([255,35,35])).astype(np.uint8)
            summary['_overlay']=overlay
            summary['_mask']=mask.astype(np.uint8)*255
        return summary

def auto_grade(raw,summary,confirmed=False):
    w=summary.get('otomatik_aday_mm')
    if confirmed and w is not None:
        return hybrid_grade(raw,w)[0]
    return None
