import json
from datetime import date
import pandas as pd
import streamlit as st
from building_rules import category, exterior, interior, aggregate, GRADES, TYPES
import project_storage as db

def building_select(key):
    buildings=db.get_rows("ce491_buildings_v4")
    names={b["id"]:b["name"] for b in buildings}
    return st.selectbox("Bina seç",list(names),index=None,format_func=names.get,key=key)

def add_building():
    with st.expander("Yeni bina oluştur"):
        with st.form("new_building"):
            name=st.text_input("Bina adı / benzersiz saha kodu")
            if st.form_submit_button("Bina oluştur"):
                if not name.strip(): st.error("Bina adı gerekli.")
                else:
                    db.insert("ce491_buildings_v4",{"name":name.strip()})
                    st.success("Bina kaydedildi.")
                    st.rerun()

def record_element(data, filename, hash_value, payload, key):
    st.subheader("Elemanı binaya kaydet")
    add_building()
    building=building_select(key+"_building")
    a,b,c=st.columns(3)
    floor=a.text_input("Kat kodu",key=key+"_floor",help="Örnek: Z, B1, 1")
    code=b.text_input("Eleman kodu",key=key+"_code",help="Örnek: S01; aynı elemanda aynı kod")
    typ=c.selectbox("Eleman tipi",TYPES,key=key+"_type")
    grade=st.selectbox("İnceleme ile doğrulanan eleman sınıfı",GRADES,index=None,key=key+"_grade")
    confirmed=st.checkbox("Yetkin incelemeye dayalı eleman sınıfını ve kimliğini doğruladım.",key=key+"_review")
    if st.button("Fotoğrafı ve elemanı kaydet",key=key+"_save",disabled=not(building and floor.strip() and code.strip() and grade and confirmed)):
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            mime=Image.MIME.get(im.format,"application/octet-stream")
        safe_payload=json.loads(json.dumps({**payload,"filename":filename,"model_version":"Model3A"},default=str))
        db.save_element(building,floor,code,typ,grade,hash_value,data,mime,safe_payload)
        st.success("Eleman ve fotoğraf ortak depoya kaydedildi.")

def yesno(label,key):
    answer=st.radio(label,["Bilinmiyor","Hayır","Evet"],horizontal=True,key=key)
    return {"Bilinmiyor":None,"Hayır":False,"Evet":True}[answer]

def numeric(label,key):
    raw=st.text_input(label,key=key,placeholder="Ölçülmediyse boş bırak")
    if not raw.strip():return None
    value=float(raw.replace(",","."))
    from math import isfinite
    if not isfinite(value) or value<0:raise ValueError("Ölçümler negatif veya sonsuz olamaz.")
    return value

def show_building():
    add_building()
    bid=building_select("assessment_building")
    if not bid:return
    rows=db.get_rows("ce491_elements_v4",bid)
    st.caption("Sadece yetkili ve güvenli incelemede doğrulanan veriler kullanılmalıdır. Bu araç resmî karar vermez.")
    st.subheader("1. Bina kapsamı")
    system=st.selectbox("Taşıyıcı sistem",["Betonarme","Diğer"])
    area=numeric("Taban alanı (m²)","area_"+bid)
    floors_raw=numeric("Serbest kat sayısı","floors_"+bid)
    special=yesno("İzolatör, sönümleyici, özel sistem veya endüstriyel yapı var mı?","special_"+bid)
    cat=category(area,floors_raw,system,special)
    st.caption("Kategori 1: taban alanı 600 m²'den küçük, en fazla 10 serbest kat. Üst kat alanı istisnası §2.2.2.1'e göre kontrol edilmelidir.")
    st.write("Kapsam:",cat)
    st.subheader("2. Dışarıdan inceleme")
    full=yesno("Bina tamamen çökmüş mü?","full_"+bid)
    partial=yesno("Bir veya daha fazla katta göçme var mı?","partial_"+bid)
    drift=numeric("En büyük kalıcı göreli kat ötelemesi d/h (oran, ör. 0,01)","drift_"+bid)
    rotation=numeric("Farklı oturma kaynaklı rijit dönme (derece)","rotation_"+bid)
    settlement=numeric("Üniform oturma / kat yüksekliği h_u/h","settle_"+bid)
    blocked=yesno("Üniform oturma bina kullanımını engelliyor mu?","blocked_"+bid)
    unsafe=yesno("İç inceleme tehlikeli mi?","unsafe_"+bid)
    inputs=dict(full=full,partial=partial,drift=drift,rotation=rotation,settlement=settlement,blocked=blocked,unsafe=unsafe)
    out=exterior(**inputs)
    internal={}
    if cat not in ("KATEGORI_1","KATEGORI_2") and out["grade"]:
        out={"grade":None,"reason":"Kapsam doğrulanmadı; dış hasar bulgusu: "+out["reason"]}
    elif out.get("interior"):
        if cat!="KATEGORI_1":
            out={"grade":None,"reason":"Kategori 1 içeriden inceleme kapsamı sağlanmadı."}
        else:
            st.subheader("3. İçeriden inceleme")
            elements=aggregate(rows)
            df=pd.DataFrame(elements)
            if len(df):
                st.dataframe(df[["floor","element_code","element_type","confirmed_grade"]],hide_index=True)
                st.dataframe(pd.crosstab([df.floor,df.element_type],df.confirmed_grade).reindex(columns=GRADES,fill_value=0))
                critical=st.selectbox("Uzman tarafından belirlenen en hasarlı kat",sorted(df.floor.unique()),index=None,key="critical_"+bid)
                st.download_button("Eleman listesini indir",df.to_csv(index=False).encode("utf-8-sig"),"elemanlar.csv")
            else:
                critical=None
                st.info("Bu binaya henüz eleman kaydedilmemiş.")
            complete=st.checkbox("Tüm taşıyıcı sistemler, merdivenler ve en hasarlı kat değerlendirilmiştir; kayıtlar eksiksizdir.",key="complete_"+bid)
            nonstructural=yesno("Taşıyıcı olmayan elemanlarda deprem hasarı var mı?","nonstructural_"+bid)
            permit_known=st.checkbox("Yapı ruhsat tarihi biliniyor",key="permit_known_"+bid)
            permit=st.date_input("İnşaat ruhsat tarihi",value=None,min_value=date(1900,1,1),max_value=date.today(),key="permit_"+bid) if permit_known else None
            law=yesno("4708 sayılı Yapı Denetimi Kanunu kapsamında mı?","law_"+bid)
            internal=dict(critical_floor=critical,complete=complete,nonstructural=nonstructural,permit_date=permit,law4708=law)
            out=interior(rows,**internal)
    st.subheader("4. Bina hasar sınıfı")
    if out.get("grade"):
        st.metric("Araştırma amaçlı bina hasar tahmini",out["grade"])
    else:
        st.warning("Bina hasar sınıfı atanmadı.")
    st.write(out["reason"])
    st.caption("Kaynak: EK-1, §2.2.1–2.2.2.1, Şekil 2.8. Bina kullanım veya giriş izni değildir.")
    reviewed=st.checkbox("Girdileri ve karar gerekçesini kontrol ettim.",key="review_building_"+bid)
    if st.button("Bina değerlendirmesini kaydet",disabled=not reviewed):
        payload=json.loads(json.dumps(dict(category=cat,area=area,free_floors=floors_raw,system=system,special=special,exterior=inputs,interior=internal,result=out,element_snapshot=rows),default=str))
        db.insert("ce491_assessments_v4",{"building_id":bid,"payload":payload})
        st.success("Değerlendirme ve kullanılan kayıtların anlık kopyası kaydedildi.")
    with st.expander("Kayıtlı bina değerlendirmeleri"):
        history=db.get_rows("ce491_assessments_v4",bid)
        if history:
            st.dataframe(pd.DataFrame([{"Tarih":r["created_at"],"Sonuç":r["payload"]["result"].get("grade"),"Gerekçe":r["payload"]["result"]["reason"]} for r in history]),hide_index=True)
            st.download_button("Bina değerlendirmelerini indir",json.dumps(history,ensure_ascii=False,indent=2).encode("utf-8"),"bina_degerlendirmeleri.json")
        else:st.caption("Henüz değerlendirme yok.")
