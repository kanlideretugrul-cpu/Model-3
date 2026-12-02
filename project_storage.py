"""Shared server-side Supabase storage. Never expose keys to clients or logs."""
import hmac
import json
from urllib.parse import urlparse
from uuid import uuid4
import requests
import streamlit as st

BUCKET = "ce491-private-v4"

def gate():
    try:
        password = str(st.secrets["team_password"])
        url = str(st.secrets["SUPABASE_URL"]).rstrip("/")
        key = str(st.secrets["SUPABASE_SERVICE_ROLE_KEY"])
        parsed = urlparse(url)
        if parsed.scheme!="https" or not parsed.hostname or not parsed.hostname.endswith(".supabase.co") or len(password)<16 or not key:
            raise ValueError("Invalid configuration")
    except Exception:
        st.warning("Ortak depo için Streamlit Secrets yapılandırılmalı. Analizler kayıt olmadan kullanılabilir.")
        return False
    if not st.session_state.get("ce491_access"):
        with st.form("ce491_login"):
            entered = st.text_input("Ekip erişim parolası",type="password")
            if st.form_submit_button("Giriş"):
                if hmac.compare_digest(entered.encode(),password.encode()):
                    st.session_state["ce491_access"]=True
                    st.rerun()
                else:
                    st.error("Parola yanlış.")
        st.stop()
    if st.sidebar.button("Ekip oturumunu kapat"):
        st.session_state.clear()
        st.rerun()
    return True

def call(method,path,**kwargs):
    url=str(st.secrets["SUPABASE_URL"]).rstrip("/")
    key=str(st.secrets["SUPABASE_SERVICE_ROLE_KEY"])
    headers={"apikey":key,"Authorization":"Bearer "+key,**kwargs.pop("headers",{})}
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
