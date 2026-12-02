"""CE491 Model 1B: optional measured structural crack width. Research only."""
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import ce491_yol1 as core

ABC = ['A','B','C']

def visual_matrix(features):
    return np.concatenate([features[n] for n in core.BACKBONES], axis=1)

def fit_fusion(features, widths, grades, ix):
    w=np.asarray(widths,float); g=np.asarray(grades)
    ix=np.asarray(ix); ix=ix[np.isfinite(w[ix]) & (w[ix]>0) & np.isin(g[ix], ABC)]
    if any(np.sum(g[ix]==c)<5 for c in ABC):
        raise ValueError('A/B/C ölçülmüş eğitim örneği yetersiz.')
    x=visual_matrix(features)[ix]
    scaler=StandardScaler().fit(x)
    pca=PCA(n_components=min(32,len(ix)-1,x.shape[1]), random_state=42).fit(scaler.transform(x))
    z=pca.transform(scaler.transform(x))
    zs=StandardScaler().fit(z)
    z=zs.transform(z)
    ws=StandardScaler().fit(np.log1p(w[ix]).reshape(-1,1))
    wv=ws.transform(np.log1p(w[ix]).reshape(-1,1))
    models={}
    for alpha in (1.,3.,10.):
        for c in (.1,1.):
            key=f'fusion_w{alpha:g}_C{c:g}'
            models[key]={'alpha':alpha,'clf':LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=42).fit(np.column_stack([z,alpha*wv]),g[ix])}
    return {'scaler':scaler,'pca':pca,'zs':zs,'ws':ws,'models':models,'min':float(w[ix].min()),'max':float(w[ix].max()),'train_count':int(len(ix))}

def combine(raw, features, widths, bundle, method):
    raw=np.asarray(raw,dtype=object); out=raw.copy(); w=np.asarray(widths,float)
    if method=='image_only': return out
    # Only measured, positive, confirmed concrete crack widths; D and rejected views are never downgraded.
    eligible=np.isfinite(w)&(w>0)&np.isin(raw,core.GRADES[:4])
    for i in np.flatnonzero(eligible):
        floor='A' if w[i]<=.5 else 'B' if w[i]<=3 else 'C'
        out[i]=max([raw[i],floor],key=core.GRADES.index)
    if method=='rule_only': return out
    if method not in bundle['models']: raise ValueError('Unknown method')
    supported=eligible & (w>=bundle['min']) & (w<=bundle['max'])
    ix=np.flatnonzero(supported)
    if len(ix):
        m=bundle['models'][method]
        z=bundle['zs'].transform(bundle['pca'].transform(bundle['scaler'].transform(visual_matrix(features)[ix])))
        v=bundle['ws'].transform(np.log1p(w[ix]).reshape(-1,1))
        p=m['clf'].predict(np.column_stack([z,m['alpha']*v]))
        for i,q in zip(ix,p): out[i]=max([out[i],q],key=core.GRADES.index)
    return out

class HybridPredictor:
    def __init__(self, model_dir, device='auto'):
        import torch
        self.root=Path(model_dir); self.payload=joblib.load(self.root/'classifier.joblib')
        self.bundle=joblib.load(self.root/'width_fusion.joblib')
        self.device=core.torch_device(device)
        self.networks={n:core.backbone(n,state_path=self.root/'backbones'/f'{n}.pt').to(self.device).eval() for n in core.BACKBONES}
    def predict(self,image_path,width_mm=None,confirmed_concrete_crack=False):
        import torch
        w=core.parse_width(width_mm,allow_missing=True)
        if np.isfinite(w) and w>0 and not confirmed_concrete_crack:
            raise ValueError('Pozitif ölçümün deprem kaynaklı taşıyıcı beton çatlağı olduğunu doğrula; aksi halde boş bırak.')
        t=core.image_tensor(image_path,self.payload['config']['image_size']).unsqueeze(0).to(self.device)
        with torch.inference_mode(): f={n:m(t).cpu().numpy() for n,m in self.networks.items()}
        p,agree=core.predict_features(self.payload,f)
        raw=np.array([self.payload['labels'][int(p[0])]],dtype=object)
        selected=self.bundle['selected']
        final=combine(raw,f,[w],self.bundle,selected)[0]
        return {'ham_tahmin':str(raw[0]),'genislik_kontrollu_tahmin':str(final),'genislik_mm':float(w) if np.isfinite(w) else None,'yontem':selected,'uye_oy_orani':float(agree[0]),'not':'Araştırma tahmini; mühendis doğrulaması gerekir. Oy oranı kalibre edilmiş olasılık değildir.'}
