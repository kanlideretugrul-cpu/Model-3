"""CE491 Model 1 inference. Original preprocessing and six-member voting unchanged."""
import hashlib, io, json, math, threading, tempfile, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import joblib
import torch
from ce491_width_fusion import combine
from ce491_yol1 import BACKBONES, GRADES, REJECT, backbone, image_tensor, predict_features, decision, predict_types, norm, sha_file

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'model'
LABELS = GRADES + [REJECT]
Image.MAX_IMAGE_PIXELS = 40_000_000

def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def pixel_hash(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > Image.MAX_IMAGE_PIXELS or min(im.size) < 16:
            raise ValueError('Fotoğraf boyutu uygun değil.')
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()

def normalize_label(v):
    s = norm(v)
    if s in ('o','0','hasarsiz','o_tipi'): return 'O'
    if s in ('degerlendirilemez','uygun_degil','siva','siva_catlagi','siva_hasari'): return REJECT
    if s in ('a','b','c','d'): return s.upper()
    raise ValueError(f'Geçersiz sınıf: {v}')

def parse_optional_width(v):
    if v is None or str(v).strip().lower() in ('','nan','none','<na>','bilinmiyor','olculmedi','ölçülmedi','-'): return None
    w = float(str(v).strip().replace(',','.'))
    if not math.isfinite(w) or w < 0: raise ValueError('Çatlak genişliği sonlu ve negatif olmayan bir sayı olmalı.')
    return w

def hybrid_grade(raw, width):
    # Only for measured earthquake-induced structural concrete crack, not plaster.
    # Width is a lower-bound criterion, never downgrades D, never overrides reject.
    if raw == REJECT or width is None or width == 0: return raw, None
    floor = 'A' if width <= .5 else 'B' if width <= 3 else 'C'
    return GRADES[max(GRADES.index(raw),GRADES.index(floor))], floor

class Engine:
    def __init__(self):
        torch.set_num_threads(2)
        self.payload = joblib.load(MODEL/'classifier.joblib')
        assert self.payload['labels'] == LABELS and self.payload['config']['primary_mode']=='image_only'
        self.bundle=joblib.load(MODEL/"width_fusion.joblib")
        self.meta=json.loads((MODEL/'metadata.json').read_text())
        digests=json.loads((MODEL/'tensor_hashes.json').read_text())
        self.networks={}; self.lock=threading.RLock()
        for name in BACKBONES:
            path=MODEL/'backbones'/f'{name}.pt'
            if path.is_file():
                if sha_file(path)!=self.meta['backbone_sha256'][name]: raise RuntimeError(f'{name}: yerel ağırlık SHA-256 uyuşmuyor.')
                model=backbone(name,state_path=path)
            elif list(path.parent.glob(path.name+'.part*')):
                # Optional exact training weights in GitHub-browser-sized chunks.
                parts=sorted(path.parent.glob(path.name+'.part*'))
                with tempfile.TemporaryDirectory() as td:
                    joined=Path(td)/path.name
                    with joined.open('wb') as out:
                        for part in parts:
                            with part.open('rb') as src: shutil.copyfileobj(src,out)
                    if sha_file(joined)!=self.meta['backbone_sha256'][name]: raise RuntimeError(f'{name}: parçalı ağırlık dosyaları eksik veya bozuk.')
                    model=backbone(name,state_path=joined)
            else:
                # Same explicit ImageNet V1 weights used in training. Fail closed on mismatch.
                model=backbone(name,pretrained=True)
            if state_digest(model.state_dict()) != digests[name]:
                raise RuntimeError(f'{name}: eğitimdeki ağırlıklarla uyuşmuyor. Orijinal .pt dosyalarını model/backbones içine ekleyin.')
            self.networks[name]=model

    def predict(self,data,width=None):
        width=parse_optional_width(width)
        # Match original preprocessing exactly (letterbox, EXIF, normalization).
        with self.lock, torch.inference_mode():
            t=image_tensor(io.BytesIO(data),self.payload['config']['image_size']).unsqueeze(0)
            features={name: net(t).cpu().numpy().astype(np.float32) for name,net in self.networks.items()}
            pred, agreement=predict_features(self.payload,features)
            raw=self.payload['labels'][int(pred[0])]
            w=[np.nan if width is None else width]
            adjusted=str(combine([raw],features,w,self.bundle,self.bundle['selected'])[0])
            learned=str(combine([raw],features,w,self.bundle,'fusion_w3_C0.1')[0])
        _,floor=hybrid_grade(raw,width)
        return dict(ham_tahmin=raw,uygulama_tahmini=adjusted,ogrenilmis_tahmin=learned,catlak_genisligi_mm=width,genislik_alt_sinifi=floor,uye_oy_orani=float(agreement[0]),durum='degerlendirilemez' if raw==REJECT else 'arastirma_tahmini')
