"""Shared server-side Supabase storage. Never expose keys to clients or logs."""
import json
from urllib.parse import urlparse
from uuid import uuid4
import requests
import streamlit as st

BUCKET = "ce491-private-v4"

def gate():
    # The deployment operator must restrict access in Streamlit Cloud.
    # This flag is a configuration acknowledgement, not authentication.
    try:
        url = str(st.secrets["SUPABASE_URL"]).rstrip("/")
        key = str(st.secrets.get("SUPABASE_SECRET_KEY","") or st.secrets.get("SUPABASE_SERVICE_ROLE_KEY",""))
        parsed = urlparse(url)
        if parsed.scheme!="https" or not parsed.hostname or not parsed.hostname.endswith(".supabase.co") or not key:
            raise ValueError("Invalid configuration")
        if st.secrets.get("CE491_PRIVATE_APP_CONFIRMED",False) is not True:
            st.warning("Ortak depo kapalı. Streamlit erişimini özel yapın ve Secrets onayını ekleyin.")
            return False
    except Exception:
        st.info("Ortak depo henüz yapılandırılmadı; fotoğraf analizi ve test kullanılabilir.")
        return False
    return True

def call(method,path,**kwargs):
    url=str(st.secrets["SUPABASE_URL"]).rstrip("/")
    key=str(st.secrets.get("SUPABASE_SECRET_KEY","") or st.secrets.get("SUPABASE_SERVICE_ROLE_KEY",""))
    headers={"apikey":key,**kwargs.pop("headers",{})}
    if not key.startswith("sb_secret_"):
        headers["Authorization"]="Bearer "+key
    try:
        response=requests.request(method,url+path,headers=headers,timeout=45,**kwargs)
    except requests.RequestException:
        raise RuntimeError("Depo bağlantısı başarısız; kaydın durumunu kontrol edip yeniden deneyin.") from None
    if not response.ok:
        raise RuntimeError(f"Depo isteği başarısız (HTTP {response.status_code}). Şema ve yetkiyi kontrol edin.")
    return response

def get_rows(table,building_id=None):
    rows=[]
    while True:
        params={"select":"*","order":"created_at.asc,id.asc","limit":500,"offset":len(rows)}
        if building_id:
            params["building_id"]="eq."+str(building_id)
        part=call("GET","/rest/v1/"+table,params=params).json()
        rows.extend(part)
        if len(part)<500:
            return rows

def insert(table,row):
    return call("POST","/rest/v1/"+table,json=row,headers={"Prefer":"return=representation"}).json()[0]

def save_element(building_id,floor,code,typ,grade,hash_value,data,mime,payload):
    # One picture may not be counted as multiple elements of the same building.
    existing=get_rows("ce491_elements_v4",building_id)
    if any(r["image_hash"]==hash_value for r in existing):
        raise ValueError("Bu görüntü bu binaya daha önce kaydedilmiş.")
    identifier=str(uuid4())
    path=f"{building_id}/{identifier}"
    call("POST",f"/storage/v1/object/{BUCKET}/{path}",data=data,
         headers={"Content-Type":mime,"x-upsert":"false"})
    try:
        return insert("ce491_elements_v4",dict(id=identifier,building_id=building_id,floor=floor.strip(),
            element_code=code.strip(),element_type=typ,confirmed_grade=grade,image_hash=hash_value,
            photo_path=path,payload=payload))
    except Exception:
        # Preserve object if DB insert outcome is uncertain; no false success.
        raise RuntimeError("Fotoğraf depoya gönderildi; kayıt doğrulanamadı. Listeyi kontrol edin. Gerekirse yönetici sahipsiz fotoğrafı temizleyebilir.") from None

def get_photo(path):
    return call("GET",f"/storage/v1/object/authenticated/{BUCKET}/{path}").content
