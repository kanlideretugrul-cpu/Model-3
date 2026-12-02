import io, json, zipfile, unicodedata
from pathlib import PurePosixPath
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from engine import Engine, MODEL, LABELS, REJECT, pixel_hash, normalize_label, parse_optional_width, norm
from crack_engine import CrackEngine, reference_scale, auto_grade
from yolo_engine import show_model3, evaluate_model3
from building_ui import record_element, show_building
import project_storage as storage

st.set_page_config(page_title='CE491 DamageAI | Model 4', page_icon='🏗️', layout='wide')
NAMES={**{c:f'{c} sınıfı' for c in LABELS[:-1]},'O':'O — Hasarsız (görsel tahmin)',REJECT:'Değerlendirilemez'}
EXT={'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'}
MAX_BYTES=15*1024*1024
@st.cache_resource(show_spinner='Eğitilmiş model ve CNN ağırlıkları yükleniyor…')
def get_engine(): return Engine()
@st.cache_resource(show_spinner='SDNET ve DeepCrack ağırlıkları yükleniyor…')
def get_cracks(): return CrackEngine()
@st.cache_data
def known_hashes():
    d=pd.read_csv(MODEL/'known_hashes.csv',dtype=str)
    result=dict(zip(d.image_hash,d.split))
    for path in [MODEL/'sdnet/split_manifest.csv',MODEL/'deepcrack/train_manifest.csv',MODEL/'deepcrack/val_manifest.csv']:
        frame=pd.read_csv(path,dtype=str)
        for h in frame.loc[frame.split.isin(['train','val','valid']),'sha256']:
            result[h]='train'
    return result
def report(name): return json.loads((MODEL/'reports'/name).read_text())
def percent(x): return '—' if x is None else f'%{100*x:.2f}'
def csv_bytes(d): return d.to_csv(index=False).encode('utf-8-sig')
def filekey(s): return unicodedata.normalize('NFC',str(s).replace('\\','/').split('/')[-1]).strip().casefold()
def width_widget(key):
    return st.text_input('Ölçülmüş deprem kaynaklı beton çatlağı genişliği (mm) — opsiyonel',key=key,placeholder='Örn. 1,2 veya boş bırak',help='En geniş doğrulanmış taşıyıcı beton çatlağı. Sıva, rötre veya nedeni bilinmeyen çatlak için boş bırak.')
def read_image(data):
    if len(data)>MAX_BYTES: raise ValueError('Tek fotoğraf en fazla 15 MB olabilir.')
    return pixel_hash(data)

def evaluate(data,actual,width,name,seen,scale=None,confirmed=False,run_cracks=True):
    h=read_image(data); split=known_hashes().get(h,'yeni / eşleşmedi')
    if split in ('train','valid','val','excluded'): raise ValueError(f'Eğitim/doğrulama verisinde mevcut ({split}); teste alınmadı.')
    if h in seen: raise ValueError('Aynı piksel içeriği daha önce test edildi.')
    base=get_engine().predict(data,width)
    r={'foto_id':name,'gercek':actual,**base,'veri_kokeni':split,'image_hash':h,
       'model2_tahmin':base['uygulama_tahmini'],'otomatik_tahmin':None,'catlak_modulu_hata':None,
       'model2_durum':'manuel veya görsel'}
    if run_cracks:
        try:
            c=get_cracks().analyze(data,scale)
            r.update(c)
            r['otomatik_tahmin']=auto_grade(base['ham_tahmin'],c,confirmed)
            if width is None and r['otomatik_tahmin'] is not None:
                r['model2_tahmin']=r['otomatik_tahmin']
                r['model2_durum']='deneysel otomatik genişlik'
        except Exception as e:
            r['catlak_modulu_hata']=str(e)
            r['model2_durum']='çatlak modülü hata; Model 1B'
    else:r['model2_durum']='çatlak modülü çalıştırılmadı'
    r.update(evaluate_model3(data,r['model2_tahmin']))
    return r

def result_table(rows):
    if not rows:return
    d=pd.DataFrame(rows)
    structural=d[d.gercek.isin(['O','A','B','C','D'])].copy()
    valid=structural[structural.model3_tahmin.notna()] if 'model3_tahmin' in structural else structural.iloc[0:0]
    correct=int(valid.gercek.eq(valid.model3_tahmin).sum()) if len(valid) else 0
    st.subheader('Model 3A — genel başarı oranı')
    if len(structural):
        st.metric('Başarı (%)',f'%{100*correct/len(structural):.2f}')
        st.caption(f'{correct}/{len(structural)} doğru; YOLO hataları başarısız sayılır. X gerçek etiketleri bu orana dahil değildir.')
    else:st.info('O/A/B/C/D etiketli test fotoğrafı yok.')
    st.caption('Bu oturumun test oranıdır. YOLO eğitim geçmişi ve bina bazında bağımsızlık doğrulanmadı; bağımsız saha başarısı değildir.')
    with st.expander('Ayrıntılı test raporu'):
        if len(valid):
            st.write('Başarılı işlem gören örnek sayısı:',len(valid))
            st.write('Macro F1 (işlenen örnekler):',percent(f1_score(valid.gercek,valid.model3_tahmin,labels=['O','A','B','C','D'],average='macro',zero_division=0)))
            st.dataframe(pd.DataFrame(confusion_matrix(valid.gercek,valid.model3_tahmin,labels=LABELS),index=LABELS,columns=LABELS))
        st.dataframe(d.drop(columns='image_hash'),hide_index=True)
    st.download_button('Test sonuçlarını indir (CSV)',csv_bytes(d),'CE491_Model3_test.csv','text/csv',key='download_results')


def yes(v):
    return norm(v) in ('evet','yes','true','1','1_0','onayli')
def load_labels(upload):
    data=io.BytesIO(upload.getvalue())
    if upload.name.lower().endswith('.xlsx'):
        book=pd.ExcelFile(data);df=pd.read_excel(book,sheet_name='Veriler' if 'Veriler' in book.sheet_names else 0,dtype=object)
    else:df=pd.read_csv(data,sep=None,engine='python',dtype=object,encoding='utf-8-sig')
    aliases={'photo_id':'foto_id','foto_adi':'foto_id','fotograf_adi':'foto_id','fotograf':'foto_id','filename':'foto_id','image':'foto_id','damage_class':'hasar_sinifi','class':'hasar_sinifi','sinif':'hasar_sinifi','gercek':'hasar_sinifi','catlak_genisligi':'catlak_genisligi_mm','crack_width_mm':'catlak_genisligi_mm','reference_mm':'referans_mm','reference_px':'referans_px'}
    df.columns=[aliases.get(norm(c),norm(c)) for c in df.columns]
    if df.columns.duplicated().any() or not {'foto_id','hasar_sinifi'}<=set(df):raise ValueError('Excel başlıkları foto_id, hasar_sinifi olmalı.')
    labels={};conflicts=set();errors=[]
    for _,r in df.iterrows():
        if pd.isna(r.foto_id) or pd.isna(r.hasar_sinifi):continue
        k=filekey(r.foto_id)
        try:
            pair=(normalize_label(r.hasar_sinifi),parse_optional_width(r.get('catlak_genisligi_mm')),reference_scale(r.get('referans_mm'),r.get('referans_px')),yes(r.get('beton_catlagi_onayli','')))
        except Exception as e:errors.append(f'{r.foto_id}: {e}');conflicts.add(k);continue
        if k in labels and labels[k]!=pair:conflicts.add(k);errors.append(f'{r.foto_id}: çelişkili etiket veya ölçüm.')
        labels[k]=pair
    for k in conflicts:labels.pop(k,None)
    return labels,errors
def zip_images(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries=[i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in EXT and '__MACOSX' not in i.filename]
        if len(entries)>300 or sum(i.file_size for i in entries)>250*1024*1024: raise ValueError('Bir test paketi en fazla 300 fotoğraf ve açılmış 250 MB olabilir. Küçük partilere ayırın.')
        for i in entries:
            if i.file_size>MAX_BYTES: yield i.filename,None; continue
            yield i.filename,z.read(i)


def show_original_reports():
    st.subheader('Eğitim raporları — farklı görevler')
    for folder,name,metrics in [
      (MODEL/'reports','Model 1B: hasar sınıflandırması',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Balanced Accuracy','balanced_accuracy')]),
      (MODEL/'sdnet','SDNET2018: çatlak var/yok',[('Accuracy','accuracy'),('Macro F1','macro_f1'),('Çatlak Recall','crack_recall')]),
      (MODEL/'deepcrack','DeepCrack: piksel segmentasyonu',[('Dice','dice'),('IoU','iou'),('Recall','recall'),('Pixel Accuracy','pixel_accuracy')])]:
        st.markdown('**'+name+'**')
        fname='test_selected_metrics.json' if folder.name=='reports' else 'test_metrics.json'
        try:
            m=json.loads((folder/fname).read_text());cols=st.columns(len(metrics))
            for c,(label,key) in zip(cols,metrics):c.metric(label,percent(m.get(key)))
            with st.expander(name+' — özgün test raporu'):
                cm=folder/('test_selected_confusion_matrix.csv' if folder.name=='reports' else 'test_confusion_matrix.csv')
                if cm.is_file():st.dataframe(pd.read_csv(cm,index_col=0),use_container_width=True)
                else:st.warning('Matris dosyası bulunamadı; test sayfası çalışmaya devam eder.')
                st.json(m)
        except (OSError,ValueError) as e:st.warning(f'Rapor okunamadı: {e}')
    st.info('Birleşik Model 2 için önceden ölçülmüş hasar sınıflandırma doğruluğu yoktur. Yukarıdaki raporlar ayrı görevleri gösterir.')
def reference_widgets(key):
    a,b=st.columns(2)
    mm=a.text_input('Referans uzunluğu (mm)',key=key+'mm',placeholder='Örn. 50')
    px=b.text_input('Aynı referans uzunluğu (piksel)',key=key+'px',placeholder='Örn. 200')
    return mm,px
def show_cracks(c):
    if not c:return
    a,b=st.columns(2)
    a.metric('SDNET çatlak aday yamaları',f"{c['sdnet_pozitif_yama']} / {c['sdnet_yama_sayisi']}")
    b.metric('Segmentasyon çatlak aday piksel oranı',percent(c['maske_piksel_orani']))
    st.caption('SDNET ve segmentasyon bağımsız çalışır. Negatif sonuç hasarsızlığı kanıtlamaz. Skorlar kalibre edilmiş olasılık değildir.')
    if c['sdnet_catlak_adayi']!=c['segment_catlak_adayi']:st.warning('İki çatlak modülü arasında uyuşmazlık var; görsel kontrol gerekli.')
    if '_overlay' in c:
        a,b=st.columns(2);a.image(c['_overlay'],caption='Segmentasyon maskesi – kırmızı aday bölgeler',use_container_width=True)
        b.image(c['_mask'],caption='Tahmin edilen piksel maskesi',use_container_width=True)
    st.caption(f"Orijinal: {c['orijinal_boyut']} · İşlenen: {c['analiz_boyutu']}")
    if c['yeniden_boyutlandirildi']:st.warning('Bellek sınırı nedeniyle görüntü küçültüldü. Bu analizde mm ölçümü kapalı. Ölçüm için en uzun kenarı en fazla 1600 piksel olan orijinal yakın çekim/kırpılmış fotoğraf kullan; referansı aynı görüntüden ölç.')
    table=pd.DataFrame({'Ölçüm':['Medyan','P95','Maksimum'],'px':[c['median_px'],c['p95_px'],c['max_px']],'mm (deneysel)':[c['median_mm'],c['p95_mm'],c['max_mm']]})
    st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    if c['otomatik_aday_mm'] is None:st.info('Otomatik genişlik sınıf kontrolüne uygun bulunmadı: ölçek, çözünürlük, maske veya örnek sayısı yetersiz olabilir.')
    else:st.caption('Maksimum maske genişliği deneysel adaydır; sıva çatlağı, birleşimler veya maske hataları sonucu büyütebilir. Fiziksel ölçümle doğrulanmalıdır.')

st.sidebar.title('CE491 DamageAI')
st.sidebar.caption('Model 4 · MRDenseNet + SDNET + DeepCrack + YOLO11s + Kategori 1')
DEPOT_READY=storage.gate()
page=st.sidebar.radio('İşlem seç',['1. Eleman hasar sınıfı','2. Doğruluk oranı','3. Bina hasar sınıfı'])
st.sidebar.divider()
st.sidebar.caption('MobileNetV2 · ResNet50 · DenseNet201 | SDNET MobileNetV2 | DeepCrack ResNet18 U-Net | YOLO11s')
st.title({'1':'Eleman hasar sınıfı','2':'Doğruluk oranı','3':'Bina hasar sınıfı'}[page[0]])
st.caption('CE491 Bitirme Projesi | Araştırma prototipi; resmî hasar veya güvenli kullanım kararı değildir.')
if page.startswith('1'):
    if st.button('Yeni analiz / temizle'):
        st.session_state['single_id']=st.session_state.get('single_id',0)+1;st.session_state.pop('single_result',None);st.rerun()
    sid=st.session_state.get('single_id',0)
    source=st.radio('Fotoğraf kaynağı',['Dosya seç','Fotoğraf çek'],horizontal=True,key=f'source_{sid}')
    img=st.file_uploader('Eleman fotoğrafı',type=['jpg','jpeg','png','webp','bmp','tiff','tif'],key=f'photo_{sid}') if source=='Dosya seç' else st.camera_input('Fotoğraf çek',key=f'camera_{sid}')
    if img:
        try:read_image(img.getvalue());st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(img.getvalue()))),caption=img.name,width=320)
        except Exception as e:st.error(str(e))
    w=width_widget(f'width_{sid}')
    manual=st.checkbox('Varsa girilen manuel ölçüm deprem kaynaklı taşıyıcı beton çatlağına aittir.',key=f'manual_{sid}')
    st.markdown('**Otomatik çatlak analizi — isteğe bağlı ölçek**')
    mm,px=reference_widgets(f'ref_{sid}')
    st.caption('Fotoğraftaki bilinen uzunluk ve piksel mesafesi aynı çatlak düzleminde olmalıdır. Ölçek yoksa iki alanı boş bırak.')
    scale_ok=st.checkbox('Referans çatlakla aynı düzlemde, perspektif etkisi giderilmiş ve ölçek doğrulanmış.',key=f'scale_{sid}')
    settings=(w,manual,mm,px,scale_ok)
    if st.button('Hasarı analiz et',type='primary',disabled=img is None):
        try:
            data=img.getvalue();h=read_image(data);width=parse_optional_width(w);scale=reference_scale(mm,px)
            if width and not manual:raise ValueError('Manuel ölçümün beton çatlağına ait olduğunu onayla.')
            if scale is not None and not scale_ok:raise ValueError('Fiziksel referansı onayla veya iki referans alanını boş bırak.')
            with st.spinner('Hasar sınıfı, çatlak yamaları ve segmentasyon hesaplanıyor…'):
                base=get_engine().predict(data,width)
                try:c=get_cracks().analyze(data,scale,visuals=True);err=None
                except Exception as e:c=None;err=str(e)
            st.session_state['single_result']=(h,settings,base,c,err)
        except Exception as e:st.session_state.pop('single_result',None);st.error(f'Analiz başarısız: {e}')
    result=st.session_state.get('single_result')
    if img and result:
        try:same=read_image(img.getvalue())==result[0] and settings==result[1]
        except Exception:same=False
        if same:
            _,_,base,c,err=result
            if err:st.error('Çatlak modülü çalışmadı; mevcut Model 1B sonucu korunuyor. '+err)
            with st.expander('MRDenseNet — sınıflandırma detayları'):
                a,b=st.columns(2);a.metric('Ham MRDenseNet',NAMES[base['ham_tahmin']]);b.metric('Model 1B',NAMES[base['uygulama_tahmini']])
                st.caption('Üye oy oranı: '+percent(base['uye_oy_orani'])+' (kalibre edilmiş olasılık değil).')
            with st.expander('SDNET ve DeepCrack — çatlak analizi'):
                show_cracks(c)
            confirmed=False
            if c and c['otomatik_aday_mm'] is not None:
                confirmed=st.checkbox('Maskeyi ve ölçeği inceledim; ölçüm taşıyıcı beton çatlağına ait. Deneysel otomatik sınıf kontrolünü göster.',key='auto_'+str(sid)+result[0][:12]+str(settings))
            ag=auto_grade(base['ham_tahmin'],c or {},confirmed)
            final=base['uygulama_tahmini'] if base['catlak_genisligi_mm'] is not None or ag is None else ag
            with st.expander('Model 2 — ayrıntılar'):
                a,b=st.columns(2);a.metric('Model 2 — araştırma tahmini',NAMES[final]);b.metric('Otomatik genişlik destekli alternatif',NAMES[ag] if ag else '—')
            if base['catlak_genisligi_mm'] is not None:st.caption('Manuel ölçüm öncelikli. Otomatik alternatif karşılaştırma içindir.')
            if base['ham_tahmin']==REJECT:st.warning('Değerlendirilemez sonuç korunuyor; mühendis incelemesi gerekli.')
            st.caption('SDNET ve segmentasyon bir hasar derecesi veya sıva/beton ayrımı sağlamaz. Otomatik aday onaylanmadan sınıf değişmez; D sınıfı düşürülmez.')
            headline=st.empty()
            with st.expander('YOLO hasar analizi ve donatı burkulması',expanded=False):
                extra=show_model3(img.getvalue(),final,f'yolo_{sid}_'+result[0][:12])
            grade=extra.get('model3_onayli_tahmin',final)
            headline.metric('Nihai Model 3A araştırma tahmini',NAMES.get(grade,str(grade)))
            if extra.get('yolo_hata') or err:st.warning('Bir analiz modülü başarısız; sonuç eksik modüllerle üretildi.')
            st.caption('Otomatik YOLO adayı detaylarda; doğrulanmamış tespit nihai onaylı tahmini yükseltmez.')
            export={'foto_id':img.name,**base,**{k:v for k,v in (c or {}).items() if not k.startswith('_')},'model2_tahmin':final,'otomatik_tahmin':ag,'catlak_modulu_hata':err}
            export.update(extra)
            if DEPOT_READY:
                try:record_element(img.getvalue(),img.name,result[0],export,f'record_{sid}_'+result[0][:12])
                except Exception as e:st.error(str(e))
            st.download_button('Analizi indir (CSV)',csv_bytes(pd.DataFrame([export])),'CE491_Model3_analiz.csv','text/csv')
        else:st.caption('Girdi değişti; yeni analiz başlat.')
elif page.startswith('3'):
    if DEPOT_READY:
        try:show_building()
        except Exception as e:st.error(str(e))
    else:st.info('Bina kayıtları için ortak depo yapılandırması gerekir.')
else:
    st.caption('Başarı oranı Model 3A otomatik adayının O/A/B/C/D test sonuçlarından hesaplanır. Manuel hasar onayı ve RBM bu ölçüme dahil değildir.')
    with st.expander('Özgün eğitim raporları — farklı görevler'):
        show_original_reports()
        st.write('YOLO11s 640 validation: mAP50 %25,70; mAP50–95 %13,70. Bunlar hasar sınıflandırma doğruluğu değildir.')
    st.divider();st.subheader('Yeni doğruluk testi')
    st.caption('Gerçek sınıfı sen belirlersin. Tam piksel kopyaları eğitim/doğrulamadan dışlanır; aynı elemanın farklı fotoğrafları veya veri seti kırpımları otomatik belirlenemez.')
    if st.button('Test listesini sıfırla'):
        st.session_state['tests']=[];st.session_state['test_errors']=[];st.session_state['test_id']=st.session_state.get('test_id',0)+1;st.rerun()
    tid=st.session_state.get('test_id',0);rows=st.session_state.setdefault('tests',[]);errors=st.session_state.setdefault('test_errors',[])
    run_cracks=True
    method=st.radio('Test yöntemi',['Tek tek fotoğraf','Toplu fotoğraf + Excel/CSV'],horizontal=True)
    if method=='Tek tek fotoğraf':
        img=st.file_uploader('Test fotoğrafı',type=['jpg','jpeg','png','webp','bmp','tiff'],key=f'test_{tid}')
        actual=st.selectbox('Gerçek hasar sınıfı',LABELS,index=None,format_func=lambda x:NAMES[x],key=f'actual_{tid}')
        width=width_widget(f'test_width_{tid}')
        manual=st.checkbox('Varsa manuel ölçüm taşıyıcı beton çatlağına ait.',key=f'tm_{tid}')
        mm,px=reference_widgets(f'tref_{tid}')
        confirmed=st.checkbox('Ölçek ve taşıyıcı beton çatlağı doğrulandı; deneysel otomatik genişlik karşılaştırmasına izin ver.',key=f'tc_{tid}')
        if st.button('Test et ve listeye ekle',type='primary',disabled=img is None or actual is None):
            try:
                w=parse_optional_width(width);scale=reference_scale(mm,px)
                if w and not manual:raise ValueError('Manuel ölçümü doğrula.')
                if scale is not None and not confirmed:raise ValueError('Referans ve çatlağı doğrula veya referansı boş bırak.')
                rows.append(evaluate(img.getvalue(),actual,w,img.name,{r['image_hash'] for r in rows},scale,confirmed,run_cracks));st.success('Test sonucu eklendi.')
            except Exception as e:st.error(str(e))
    else:
        fields=['foto_id','hasar_sinifi','catlak_genisligi_mm','referans_mm','referans_px','beton_catlagi_onayli']
        st.download_button('Etiket şablonu (CSV)',csv_bytes(pd.DataFrame(columns=fields)),'CE491_Model2_etiket_sablonu.csv','text/csv')
        st.caption('İlk iki sütun zorunlu. Genişlik ve referans alanları opsiyonel. Otomatik aday için beton_catlagi_onayli=evet ve iki referans değeri gerekir. Manuel ölçümlerin yapısal beton çatlağına ait olduğundan emin ol.')
        table=st.file_uploader('Gerçek sınıflar (Excel veya CSV)',type=['xlsx','csv'],key=f'table_{tid}')
        uploads=st.file_uploader('Test fotoğrafları (tek ZIP veya çoklu fotoğraf)',type=['zip','jpg','jpeg','png','webp','bmp','tiff','tif'],accept_multiple_files=True,key=f'batch_{tid}')
        checked=st.checkbox('Excel’deki mevcut manuel genişlikler ve onaylı referanslar kontrol edildi.',key=f'bc_{tid}')
        if st.button('Toplu testi başlat',type='primary',disabled=not(table and uploads)):
            try:
                labs,issues=load_labels(table);errors.extend(issues)
                if any((w and w>0) or s is not None for _,w,s,_ in labs.values()) and not checked:raise ValueError('Ölçüm/referans doğrulamasını onayla.')
                if len(uploads)>300 or sum(u.size for u in uploads)>150*1024*1024:raise ValueError('En fazla 300 dosya ve 150 MB yükleyin.')
                if any(u.name.lower().endswith('.zip') for u in uploads) and len(uploads)!=1:raise ValueError('Tek ZIP yükleyin.')
                items=zip_images(uploads[0].getvalue()) if uploads[0].name.lower().endswith('.zip') else ((u.name,u.getvalue()) for u in uploads)
                files=list(items);names=[filekey(n) for n,_ in files];counts=pd.Series(names).value_counts().to_dict()
                seen={r['image_hash'] for r in rows};pre=[];hashlabels={};matched=set()
                for n,data in files:
                    k=filekey(n)
                    if k not in labs:errors.append(f'{n}: etiket bulunamadı');continue
                    matched.add(k)
                    if counts[k]>1:errors.append(f'{n}: tekrarlanan dosya adı');continue
                    try:
                        if data is None:raise ValueError('15 MB sınırını aşıyor')
                        h=read_image(data);truth,w,s,confirm=labs[k]
                        hashlabels.setdefault(h,set()).add((truth,w,s,confirm));pre.append((n,data,h,truth,w,s,confirm))
                    except Exception as e:errors.append(f'{n}: {e}')
                for k in set(labs)-matched:errors.append(f'{k}: fotoğraf yüklenmedi')
                prog=st.progress(0);status=st.empty()
                for i,(n,data,h,truth,w,s,confirm) in enumerate(pre):
                    status.write(f'{i+1}/{len(pre)} — {n}')
                    try:
                        if len(hashlabels[h])>1:raise ValueError('Aynı görüntü için çelişkili etiket/ölçüm.')
                        r=evaluate(data,truth,w,n,seen,s,confirm and checked,run_cracks);rows.append(r);seen.add(h)
                    except Exception as e:errors.append(f'{n}: {e}')
                    prog.progress((i+1)/len(pre))
                status.write('Toplu test tamamlandı.');st.success(f'{len(rows)} geçerli benzersiz görüntü.')
            except Exception as e:st.error(str(e))
    result_table(rows)
    if errors:
        with st.expander(f'Atlanan kayıtlar / hatalar ({len(errors)})'):
            err=pd.DataFrame({'aciklama':errors});st.dataframe(err,hide_index=True);st.download_button('Hata listesini indir',csv_bytes(err),'CE491_Model2_test_hatalari.csv','text/csv')
