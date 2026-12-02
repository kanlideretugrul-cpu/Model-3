
import io
import math
import hashlib
import threading

from pathlib import Path
from PIL import Image, ImageOps

import streamlit as st
import pandas as pd

GRADES = ["O", "A", "B", "C", "D"]

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "model/yolo/best.pt"

CLASSES = [
    "concrete_crack",
    "core_crushing",
    "cover_crushing",
    "cover_spalling",
    "exposed_rebar",
    "rebar_buckling",
    "rebar_fracture"
]

NAMES = {
    "concrete_crack": "Beton çatlağı",
    "core_crushing": "Çekirdek beton ezilmesi",
    "cover_crushing": "Kabuk beton ezilmesi",
    "cover_spalling": "Kabuk beton dökülmesi",
    "exposed_rebar": "Açığa çıkmış donatı",
    "rebar_buckling": "Donatı burkulması",
    "rebar_fracture": "Donatı kopması",
    "permanent_axial_shortening": "Kalıcı boy kısalması",
    "permanent_shear_deformation": "Kalıcı kayma şekil değiştirmesi"
}

FLOORS = {
    "core_crushing": "D",
    "cover_crushing": "B",
    "cover_spalling": "B",
    "rebar_fracture": "D",
    "permanent_axial_shortening": "D",
    "permanent_shear_deformation": "D"
}

# Deneysel, doğrulanmamış başlangıç eşiği.
CONFIDENCE = 0.50

@st.cache_resource
def load_yolo():

    from ultralytics import YOLO

    expected = (
        WEIGHTS.parent / "weight_sha256.txt"
    ).read_text().strip()

    actual = hashlib.sha256(
        WEIGHTS.read_bytes()
    ).hexdigest()

    if actual != expected:
        raise RuntimeError("YOLO ağırlığı bozuk.")

    model = YOLO(str(WEIGHTS), task="detect")

    actual_classes = [
        model.names[i]
        for i in range(len(model.names))
    ]

    if actual_classes != CLASSES:
        raise RuntimeError(
            "YOLO sınıf sıralaması uyuşmuyor."
        )

    return model, threading.RLock()


@st.cache_data(max_entries=8, show_spinner=False)
def detect_damage(data):

    model, lock = load_yolo()

    with Image.open(io.BytesIO(data)) as im:

        image = ImageOps.exif_transpose(
            im
        ).convert("RGB")

    with lock:

        result = model.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            iou=0.50,
            device="cpu",
            verbose=False
        )[0]

        rows = []

        for box in result.boxes:

            cls = int(box.cls.item())
            conf = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            rows.append({
                "class": model.names[cls],
                "confidence": conf,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

        annotated = result.plot()

    buffer = io.BytesIO()

    Image.fromarray(
        annotated[:, :, ::-1]
    ).save(buffer, format="PNG")

    return rows, buffer.getvalue()


def fuse(base, floors):

    # Değerlendirilemez sonuç korunur.
    if base not in GRADES:
        return base

    valid = [
        x for x in floors
        if x in GRADES
    ]

    return max(
        [base] + valid,
        key=GRADES.index
    )


def automatic_candidate(base, detections):

    floors = [
        FLOORS[d["class"]]
        for d in detections
        if d["class"] in FLOORS
        and d["confidence"] >= CONFIDENCE
    ]

    return fuse(base, floors)


def parse_number(value):

    if not str(value).strip():
        return None

    number = float(
        str(value).strip().replace(",", ".")
    )

    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            "Ölçümler pozitif ve sonlu olmalıdır."
        )

    return number


def buckling_grade(delta_px, s_px, s_mm=None):

    ratio = delta_px / s_px

    delta_mm = (
        ratio * s_mm
        if s_mm is not None else None
    )

    equal_ratio = math.isclose(
        ratio, 0.05, abs_tol=1e-9
    )

    equal_mm = (
        delta_mm is not None
        and math.isclose(
            delta_mm, 15.0, abs_tol=1e-8
        )
    )

    grade = None

    if (
        ratio > 0.05 and not equal_ratio
    ) or (
        delta_mm is not None
        and delta_mm > 15
        and not equal_mm
    ):
        grade = "D"

    elif (
        ratio < 0.05
        and not equal_ratio
        and delta_mm is not None
        and delta_mm < 15
        and not equal_mm
    ):
        grade = "C"

    return ratio, delta_mm, grade


def show_model3(data, base, key):

    st.divider()

    st.header("Model 3 — YOLO Hasar Analizi")

    st.caption(
        "YOLO11s · 640 piksel · CPU · "
        "Deneysel nesne tespiti"
    )

    try:

        with st.spinner("YOLO analizi yapılıyor…"):

            detections, annotated = detect_damage(data)

    except Exception as e:

        st.error(f"YOLO modülü çalışmadı: {e}")

        return {
            "model3_tahmin": None,
            "model3_onayli_tahmin": base,
            "yolo_hata": str(e)
        }

    st.image(
        annotated,
        caption="YOLO tarafından tespit edilen bölgeler",
        width=320
    )

    if detections:

        frame = pd.DataFrame(detections)

        frame["Hasar türü"] = frame["class"].map(
            NAMES
        )

        frame["Güven skoru (%)"] = (
            frame["confidence"] * 100
        ).round(2)

        st.dataframe(
            frame[["Hasar türü", "Güven skoru (%)"]],
            hide_index=True
        )

    else:

        st.info(
            "YOLO hasar adayı tespit etmedi. "
            "Bu sonuç hasarsızlığı kanıtlamaz."
        )

    candidate = automatic_candidate(
        base, detections
    )

    st.caption(
        "Otomatik aday için başlangıç güven eşiği "
        "%50'dir. Bu eşik henüz doğrulanmamıştır."
    )

    available = list(FLOORS)

    confirmed = st.multiselect(
        "Görsel incelemede doğruladığın "
        "yapısal hasar türleri",
        available,
        format_func=lambda x: NAMES[x],
        key=key+"_confirmed", placeholder="Hasar türü seçin"
    )

    floors = [
        FLOORS[name] for name in confirmed
    ]

    # ======================================
    # DONATI BURKULMASI OLCUM MODULU
    # ======================================

    st.subheader("RBM — Donatı Burkulması Ölçümü")

    st.caption(
        "Orijinal görüntüden ölçülen yanal eksen "
        "sapması ve etriye aralığı kullanılır. "
        "YOLO kutu genişliği, burkulma değildir."
    )

    delta = st.text_input(
        "Maksimum yanal sapma δ (piksel)",
        key=key+"_delta"
    )

    spacing = st.text_input(
        "Etriye aralığı s (piksel)",
        key=key+"_spacing"
    )

    physical = st.text_input(
        "Gerçek etriye aralığı s (mm) — opsiyonel",
        key=key+"_physical"
    )

    checked = st.checkbox(
        "Donatı burkulması doğrulandı; ölçümler "
        "aynı düzlemde ve perspektif etkisi "
        "giderilmiş görüntüden alındı.",
        key=key+"_rbm_check"
    )

    rbm_class = None
    ratio = None
    delta_mm = None

    if delta or spacing or physical:

        try:

            dp = parse_number(delta)
            sp = parse_number(spacing)
            sm = parse_number(physical)

            if dp is None or sp is None:
                raise ValueError(
                    "δ ve s piksel değerleri birlikte girilmeli."
                )

            ratio, delta_mm, rbm_class = (
                buckling_grade(dp, sp, sm)
            )

            a, b, c = st.columns(3)

            a.metric(
                "δ/s", f"%{ratio*100:.2f}"
            )

            b.metric(
                "δ (mm)",
                f"{delta_mm:.2f}"
                if delta_mm is not None else "—"
            )

            c.metric(
                "Burkulma kriteri",
                rbm_class or "Belirlenemedi"
            )

            if rbm_class and checked:
                floors.append(rbm_class)

            elif not rbm_class:

                st.warning(
                    "C/D ayrımı için fiziksel ölçek "
                    "veya sınır değer incelemesi gerekli."
                )

        except ValueError as e:

            st.warning(str(e))

    final = fuse(base, floors)

    st.divider()

    a, b, c = st.columns(3)

    a.metric("Model 2", base)

    b.metric(
        "Model 3 — otomatik aday",
        candidate
    )

    c.metric(
        "Model 3 — onaylı tahmin",
        final
    )

    st.warning(
        "Araştırma prototipi. Otomatik aday doğrulanmış "
        "mühendislik kararı değildir. Yapı güvenliği "
        "veya bina kullanım kararı için kullanılamaz."
    )

    return {
        "model3_tahmin": candidate,
        "model3_onayli_tahmin": final,
        "yolo_tespit_sayisi": len(detections),
        "yolo_onayli_hasarlar": ", ".join(confirmed),
        "rbm_delta_s": ratio,
        "rbm_delta_mm": delta_mm,
        "rbm_sinif": rbm_class,
        "rbm_onay": checked,
        "yolo_hata": None
    }


def evaluate_model3(data, base):

    try:

        detections, _ = detect_damage(data)

        return {
            "model3_tahmin": automatic_candidate(
                base, detections
            ),
            "yolo_tespit_sayisi": len(detections),
            "yolo_hata": None
        }

    except Exception as e:

        return {
            "model3_tahmin": None,
            "yolo_hata": str(e)
        }
