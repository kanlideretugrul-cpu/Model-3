"""CE491 Yol 1: MRDenseNet esinli, tekrar kullanilabilir egitim sistemi.

Kaynak: Kilic et al., Safety Science 200 (2026) 107236,
doi:10.1016/j.ssci.2026.107236, bolum 3 ve 4.
Bu uygulama MATLAB kodunun birebir kopyasi degildir. Ayrintilar README_TR.md.
CNN agirliklari sabittir. Egitilen kisim NCA, kNN/SVM ve hasar tipi modelleridir.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
import uuid
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, balanced_accuracy_score)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

VERSION = "1.2.0"
GRADES = ["O", "A", "B", "C", "D"]
REJECT = "DEGERLENDIRILEMEZ"
BACKBONES = ("MobileNetV2", "ResNet50", "DenseNet201")
DIMS = dict(zip(BACKBONES, (1280, 2048, 1920)))
COMBINATIONS = [tuple(c) for r in (1, 2, 3)
                for c in itertools.combinations(BACKBONES, r)]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
UNKNOWN = {"", "bilinmiyor", "unknown", "na", "nan", "none", "olculmedi"}
TYPE_NAMES = {"beton_catlagi", "kabuk_dokulmesi", "kabuk_ezilmesi",
              "donati_gorunmesi", "donati_burkulmasi", "donati_kopmasi",
              "cekirdek_ezilmesi", "siva_catlagi", "hasar_yok",
              "kalici_boy_kisalmasi", "kalici_kayma", "diger",
              "hafif_donati_burkulmasi", "sehim_bulgusu"}


@dataclass
class Config:
    seed: int = 42
    image_size: int = 224
    batch_size: int = 16
    device: str = "auto"
    primary_mode: str = "image_width"
    compare_image_only: bool = True
    require_all_grades: bool = True
    allow_missing_width: bool = False
    train_ratio: float = .70
    val_ratio: float = .15
    test_ratio: float = .15
    cv_folds: int = 3
    feature_counts: tuple = (100, 200, 300, 400, 500)
    nca_steps: int = 60
    nca_sample_limit: int = 256
    nca_lr: float = .05
    nca_regularization: float = .001
    tune_classifiers: bool = True
    train_damage_types: bool = True
    type_labels_complete: bool = True
    min_type_examples: int = 3
    max_zip_gb: float = 20.0
    missing_images: str = "error"


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                   allow_nan=False, default=str), encoding="utf-8")


def norm(text):
    s = str(text).strip().lower().replace("ı", "i")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract(zip_path, destination, max_gb=20):
    """Arsiv disina yazma, sembolik bag ve zip bombasi kontrolleri."""
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        infos = z.infolist()
        if sum(i.file_size for i in infos) > max_gb * 1024 ** 3:
            raise ValueError("ZIP acilmis boyutu siniri asiyor.")
        for info in infos:
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or ":" in name:
                raise ValueError(f"Guvenli olmayan ZIP yolu: {name}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("ZIP sembolik bag iceremez.")
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError("ZIP yolu hedef klasor disinda.")
        z.extractall(root)
    return root


def read_table(path):
    p = Path(path)
    if p.suffix.lower() == ".xlsx":
        book = pd.ExcelFile(p)
        sheet = "Veriler" if "Veriler" in book.sheet_names else book.sheet_names[0]
        frame = pd.read_excel(p, sheet_name=sheet, dtype=object)
    elif p.suffix.lower() == ".csv":
        frame = pd.read_csv(p, sep=None, engine="python", dtype=object,
                            encoding="utf-8-sig")
    else:
        raise ValueError("Etiket tablosu .xlsx veya UTF-8 .csv olmali.")
    nonempty = ~frame.isna().all(axis=1)
    if not any(norm(c) == "excel_satiri" for c in frame.columns):
        frame["excel_satiri"] = np.arange(len(frame)) + 2
    frame = frame.loc[nonempty].reset_index(drop=True)
    aliases = {
        "foto_id": "foto_id", "foto_adi": "foto_id", "fotograf_adi": "foto_id",
        "fotograf": "foto_id", "filename": "foto_id", "image": "foto_id",
        "hasar_sinifi": "hasar_sinifi", "damage_class": "hasar_sinifi",
        "class": "hasar_sinifi", "sinif": "hasar_sinifi",
        "catlak_genisligi": "catlak_genisligi_mm",
        "catlak_genisligi_mm": "catlak_genisligi_mm",
        "crack_width_mm": "catlak_genisligi_mm",
        "hasar_tipi": "hasar_tipi", "damage_type": "hasar_tipi",
        "hasar_turu": "hasar_tipi", "bina_id": "bina_id",
        "building_id": "bina_id", "group_id": "bina_id", "split": "split",
    }
    frame.columns = [aliases.get(norm(c), norm(c)) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Ayni anlama gelen tekrarlanmis sutun basliklari var.")
    required = {"foto_id", "hasar_sinifi", "catlak_genisligi_mm", "hasar_tipi"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Eksik Excel sutunlari: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Veriler sayfasi bos. Kendi gercek kayitlarinizi girin.")
    return frame


def parse_width(value, allow_missing=False):
    if pd.isna(value) or norm(value) in UNKNOWN:
        if allow_missing:
            return float("nan")
        raise ValueError("Olculmus catlak genisligi eksik; bilinmeyen deger yerine 0 yazmayin.")
    text = str(value).strip().replace(",", ".")
    # 'mm' gibi birim metni kabul edilmez; sutun zaten mm cinsindedir.
    if not re.fullmatch(r"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        raise ValueError(f"Gecersiz genislik: {value!r}. Yalniz sayi, birim mm.")
    w = float(text)
    if not np.isfinite(w) or w < 0:
        raise ValueError("Genislik sonlu ve sifir veya pozitif olmali.")
    return w


def parse_types(value):
    if pd.isna(value) or norm(value) in UNKNOWN:
        return None  # bilinmiyor, butun tipler yok anlamina gelmez
    types = sorted({norm(t) for t in re.split(r"[;|]", str(value)) if t.strip()})
    invalid = set(types) - TYPE_NAMES
    if invalid:
        raise ValueError(f"Bilinmeyen hasar tipi: {invalid}. README'deki isimleri kullanin.")
    if "hasar_yok" in types and len(types) > 1:
        raise ValueError("hasar_yok baska bir hasar tipiyle birlikte yazilamaz.")
    return types


def connected_image_groups(frame):
    """Ayni bina VEYA ayni piksellerle bagli kayitlar ayni bolumde kalir."""
    parent = list(range(len(frame)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen_images, seen_buildings = {}, {}
    for i, row in enumerate(frame.itertuples(index=False)):
        if row.image_hash in seen_images:
            union(i, seen_images[row.image_hash])
        else:
            seen_images[row.image_hash] = i
        if row.bina_id:
            if row.bina_id in seen_buildings:
                union(i, seen_buildings[row.bina_id])
            else:
                seen_buildings[row.bina_id] = i
    return np.array([f"group_{find(i):06d}" for i in range(len(frame))])


def prepare_data(table, images, cfg: Config, report_dir=None):
    if cfg.missing_images not in {"error", "skip"}:
        raise ValueError("missing_images 'error' veya 'skip' olmali.")
    df = read_table(table)
    root = Path(images).resolve()
    if not root.is_dir():
        raise ValueError(f"Fotograf klasoru bulunamadi: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS
                   and p.is_file() and not any(q.startswith(".") for q in p.relative_to(root).parts))
    by_name = {}
    for p in paths:
        by_name.setdefault(unicodedata.normalize("NFC", p.name).casefold(), []).append(p)
    rows, errors, notes, hashes, missing_records = [], [], [], {}, []
    by_stem = {}
    for p in paths:
        by_stem.setdefault(unicodedata.normalize("NFC", p.stem).casefold(), []).append(p)
    for i, row in df.iterrows():
        try:
            if pd.isna(row["foto_id"]):
                raise ValueError("Foto adi eksik.")
            fid = str(row["foto_id"]).strip().replace("\\", "/")
            rel = PurePosixPath(fid)
            if rel.is_absolute() or ".." in rel.parts or ":" in fid:
                raise ValueError("foto_id fotograf klasorune gore goreli dosya adi olmali.")
            direct = (root / fid).resolve()
            if direct.is_file() and direct.is_relative_to(root):
                p = direct
            else:
                matches = by_name.get(unicodedata.normalize("NFC", rel.name).casefold(), [])
                if not matches:
                    alternatives = by_stem.get(unicodedata.normalize("NFC", rel.stem).casefold(), [])
                    missing_records.append({
                        "excel_satiri": int(row["excel_satiri"]), "foto_id": fid,
                        "hasar_sinifi": str(row["hasar_sinifi"]),
                        "olasi_dosyalar": " | ".join(str(q.relative_to(root)) for q in alternatives[:10]),
                        "islem": "atlandi" if cfg.missing_images == "skip" else "hata",
                        "neden": "Dosya bulunamadi. Uzanti veya dosya adi otomatik degistirilmedi."
                    })
                    if cfg.missing_images == "skip":
                        continue
                    raise ValueError(f"Dosya bulunamadi: {fid}; eslesme=0")
                if len(matches) > 1:
                    candidates = " | ".join(str(q.relative_to(root)) for q in matches[:10])
                    raise ValueError(f"Dosya adi belirsiz: {fid}. Excel'e alt klasorle birlikte yol yazin: {candidates}")
                p = matches[0]
            grade = str(row["hasar_sinifi"]).strip().upper()
            if grade == "0":
                grade = "O"
                notes.append("Sayisal 0 etiketi O harfine donusturuldu.")
            if norm(grade) in {"degerlendirilemez", "uygun_degil", "siva"}:
                grade = REJECT
            if grade not in GRADES + [REJECT]:
                raise ValueError(f"Gecersiz hasar sinifi: {grade}")
            w = parse_width(row["catlak_genisligi_mm"], cfg.allow_missing_width or
                            grade == REJECT or cfg.primary_mode == "image_only")
            types = parse_types(row["hasar_tipi"])
            negatives = parse_types(row.get("hasar_tipi_negatif", np.nan))
            if set(types or []) & set(negatives or []):
                raise ValueError("Ayni hasar tipi hem var hem yok olarak isaretli.")
            if types == ["siva_catlagi"] and grade != REJECT:
                raise ValueError("Yalniz siva catlagi olan goruntu O-A-B-C-D olarak etiketlenemez; inceleyin.")
            if types == ["hasar_yok"] and grade != "O":
                raise ValueError("hasar_yok ile eleman hasar sinifi tutarsiz; etiketi inceleyin.")
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                if min(rgb.size) < 16:
                    raise ValueError("Goruntu cok kucuk.")
                h = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            duplicate_of = hashes.get(h, "")
            hashes.setdefault(h, fid)
            group_value = row.get("bina_id", "")
            group = "" if pd.isna(group_value) else str(group_value).strip()
            split_value = row.get("split", "")
            split = "" if pd.isna(split_value) else norm(split_value)
            split = {"val": "valid", "validation": "valid", "egitim": "train",
                     "dogrulama": "valid"}.get(split, split)
            rows.append(dict(foto_id=fid, path=str(p), hasar_sinifi=grade,
                             catlak_genisligi_mm=w, hasar_tipi=types,
                             hasar_tipi_negatif=negatives,
                             excel_satiri=int(row["excel_satiri"]),
                             bina_id=group, split=split, image_hash=h,
                             duplicate_of=duplicate_of))
        except Exception as exc:
            errors.append(f"Excel satir {row.get('excel_satiri', i + 2)}: {exc}")
    if report_dir is not None:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(missing_records, columns=["excel_satiri", "foto_id", "hasar_sinifi",
            "olasi_dosyalar", "islem", "neden"]).to_csv(
            report_dir/"missing_images.csv", index=False, encoding="utf-8-sig")
        dump_json(report_dir/"input_errors.json", errors)
    if errors:
        raise ValueError("Veri kontrolu basarisiz:\n" + "\n".join(errors[:40]))
    if not rows:
        raise ValueError("Eslesen ve okunabilen etiketli fotograf yok. Klasoru ve missing_images.csv dosyasini kontrol edin.")
    out = pd.DataFrame(rows)
    if missing_records:
        notes.append(f"{len(missing_records)} etiketli fotograf bulunamadi; raporlandi ve atlandi. Bu fotograflar analiz edilmedi.")
    present = set(out.hasar_sinifi)
    if cfg.require_all_grades and not set(GRADES).issubset(present):
        raise ValueError(f"Eksik hasar siniflari: {set(GRADES)-present}. Tum 5 sinif icin ornek gerekir.")
    if len(present) < 2:
        raise ValueError("En az iki farkli sinif gerekli.")
    has_group = out.bina_id.str.len() > 0
    if has_group.any() and not has_group.all():
        raise ValueError("bina_id kullaniliyorsa her satirda doldurulmali.")
    if not has_group.any():
        notes.append("Bina kimligi yok: ayni piksellere sahip fotograflar birlikte bolunur. Yeni binalara genelleme kanitlanmis sayilmaz.")
    out["group"] = connected_image_groups(out)
    duplicate_records = []
    conflicting_groups = 0
    for digest, members in out.groupby("image_hash", sort=False):
        if len(members) < 2:
            continue
        grades = sorted(set(members.hasar_sinifi))
        width_values = sorted(set(members.catlak_genisligi_mm.dropna()))
        conflict = len(grades) > 1
        conflicting_groups += int(conflict)
        for member in members.itertuples(index=False):
            duplicate_records.append({
                "image_hash": digest, "group": member.group,
                "excel_satiri": member.excel_satiri, "foto_id": member.foto_id,
                "duplicate_of": member.duplicate_of, "hasar_sinifi": member.hasar_sinifi,
                "gruptaki_siniflar": " | ".join(grades), "sinif_celiskisi": conflict,
                "genislik_farki": len(width_values) > 1,
                "islem": "korundu_ayni_bolumde_islenir"
            })
    duplicate_count = int(out.image_hash.duplicated().sum())
    if duplicate_count:
        notes.append(f"{duplicate_count} tekrarli goruntu kaydi korundu; tum dosyalar islenir ve ayni goruntu ayni bolumde tutulur.")
    if conflicting_groups:
        notes.append(f"{conflicting_groups} ayni goruntu grubunda farkli sinif etiketleri var. Etiketler degistirilmedi; duplicate_images.csv dosyasini inceleyin.")
    if report_dir is not None:
        pd.DataFrame(duplicate_records, columns=["image_hash", "group", "excel_satiri", "foto_id",
            "duplicate_of", "hasar_sinifi", "gruptaki_siniflar", "sinif_celiskisi", "genislik_farki",
            "islem"]).to_csv(report_dir/"duplicate_images.csv", index=False, encoding="utf-8-sig")
    if REJECT not in present:
        notes.append("Degerlendirilemez ornekleri yok; bu model siva/uygunsuz goruntuleri guvenilir bicimde reddedemez.")
    labels = [g for g in GRADES + [REJECT] if g in present]
    out["target"] = out.hasar_sinifi.map({g: i for i, g in enumerate(labels)})
    used = set(out.path)
    out.attrs["image_inventory"] = {
        "image_files_found": len(paths), "matched_labeled_images": len(out),
        "unique_pixel_images": int(out.image_hash.nunique()),
        "duplicate_records_retained": duplicate_count,
        "duplicate_groups_with_class_conflicts": conflicting_groups,
        "missing_images_skipped": len(missing_records),
        "unused_files": [str(p.relative_to(root)) for p in paths if str(p) not in used]}
    out.attrs["missing_images"] = missing_records
    out.attrs["duplicate_images"] = duplicate_records
    return out, labels, sorted(set(notes))


def split_data(df, cfg):
    if not np.isclose(cfg.train_ratio + cfg.val_ratio + cfg.test_ratio, 1):
        raise ValueError("Bolme oranlari toplami 1 olmali.")
    y = df.target.to_numpy()
    g = df.group.to_numpy()
    all_classes = set(y)
    supplied = df.split.ne("")
    if supplied.any():
        if not supplied.all() or set(df.split) != {"train", "valid", "test"}:
            raise ValueError("split varsa her satir train/valid/test olmali; uc grup da gerekli.")
        result = {s: np.flatnonzero(df.split.eq(s)) for s in ("train", "valid", "test")}
    elif df.group.duplicated().any():
        group_counts = {int(c): len(set(g[y == c])) for c in all_classes}
        if min(group_counts.values()) < 4:
            raise ValueError("Ayni goruntuler birlikte tutuldugunda sinif basina en az 4 bagimsiz grup gerekir "
                             "(egitimde en az 2, dogrulamada 1, testte 1). "
                             f"Grup sayilari: {group_counts}")
        best, best_score = None, float("inf")
        for attempt in range(1000):
            tr, hold = next(GroupShuffleSplit(n_splits=1, test_size=1-cfg.train_ratio,
                            random_state=cfg.seed+attempt).split(y, y, g))
            try:
                va_rel, te_rel = next(GroupShuffleSplit(n_splits=1,
                       test_size=cfg.test_ratio/(cfg.test_ratio+cfg.val_ratio),
                       random_state=cfg.seed+1000+attempt).split(hold, y[hold], g[hold]))
            except ValueError:
                continue
            r = {"train": tr, "valid": hold[va_rel], "test": hold[te_rel]}
            if any(set(y[ix]) != all_classes for ix in r.values()):
                continue
            if any(len(set(g[tr][y[tr] == c])) < 2 for c in all_classes):
                continue
            score = sum(abs(len(r[s])/len(y)-ratio) for s, ratio in
                        zip(r, (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)))
            for ix in r.values():
                score += np.abs(np.bincount(y[ix], minlength=len(all_classes))/len(ix)
                                - np.bincount(y)/len(y)).sum()
            if score < best_score:
                best, best_score = r, score
        if best is None:
            raise ValueError("Ayni bina/goruntu gruplari korunarak tum siniflari iceren uc bolum olusturulamadi. Daha fazla bagimsiz grup veya elle split gerekli.")
        result = best
    else:
        try:
            tr, hold = train_test_split(np.arange(len(y)), test_size=1-cfg.train_ratio,
                                       stratify=y, random_state=cfg.seed)
            va, te = train_test_split(hold, test_size=cfg.test_ratio/(cfg.val_ratio+cfg.test_ratio),
                                     stratify=y[hold], random_state=cfg.seed+1)
            result = {"train": tr, "valid": va, "test": te}
        except ValueError as exc:
            raise ValueError("Sinif basina ornek sayisi train/valid/test bolmesi icin yetersiz.") from exc
    for s, ix in result.items():
        if not len(ix) or set(y[ix]) != all_classes:
            raise ValueError(f"{s} grubunda tum hasar siniflari bulunmali.")
    for a, b in itertools.combinations(result, 2):
        if set(g[result[a]]) & set(g[result[b]]):
            raise ValueError(f"Ayni bina/grup {a} ve {b} icinde: veri sizintisi.")
        if set(df.image_hash.iloc[result[a]]) & set(df.image_hash.iloc[result[b]]):
            raise ValueError(f"Ayni goruntu {a} ve {b} icinde: veri sizintisi. split etiketlerini duzeltin.")
    return {s: np.sort(ix) for s, ix in result.items()}


def inner_folds(y, groups, cfg):
    counts = [len(set(groups[y == c])) for c in np.unique(y)]
    top = min(cfg.cv_folds, min(counts))
    for k in range(top, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg.seed)
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
        if all(set(y[a]) == set(y) for a, _ in folds):
            return folds
    raise ValueError("Egitim grubunda sinif basina en az 2 bagimsiz grup gerekiyor; INCA ic dogrulama kurulamadi.")


def torch_device(name="auto"):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA/GPU bulunamadi.")
    return name


def backbone(name, pretrained=False, state_path=None):
    import torch
    from torchvision import models
    specs = {
        "MobileNetV2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
        "ResNet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
        "DenseNet201": (models.densenet201, models.DenseNet201_Weights.IMAGENET1K_V1),
    }
    factory, weight = specs[name]
    model = factory(weights=weight if pretrained else None, progress=False)
    if name == "ResNet50":
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    if state_path:
        model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def image_tensor(path, size=224):
    import torch
    # Merkez kirpmasi yok: hasar kenarlarda ise kaybolmasin. En-boy orani korunur.
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR,
                           color=(124, 116, 104))
        array = np.asarray(rgb, dtype=np.float32).copy() / 255.0
    array = (array - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def extract_features(df, cfg, cache_dir, weights_dir):
    import torch
    cache_dir, weights_dir = Path(cache_dir), Path(weights_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    device = torch_device(cfg.device)
    print(f"Ozellik cikarma aygiti: {device}", flush=True)
    key = hashlib.sha256(json.dumps({"images": df.image_hash.tolist(), "size": cfg.image_size,
          "code": VERSION, "torch": torch.__version__, "vision": importlib.metadata.version("torchvision"),
          "weights": "IMAGENET1K_V1", "preprocessing": "RGB-EXIF-letterbox-imagenet-v1"}, sort_keys=True).encode()).hexdigest()[:24]
    features = {}
    for name in BACKBONES:
        wp = weights_dir / f"{name}.pt"
        if wp.exists():
            net = backbone(name, state_path=wp)
        else:
            net = backbone(name, pretrained=True)
            torch.save(net.state_dict(), wp)
        # Degisen/yenilenen agirlik dosyasi eski ozelliklerle karismasin.
        weight_key = sha_file(wp)[:16]
        cached = cache_dir / f"{key}_{name}_{weight_key}.npy"
        if cached.exists():
            feat = np.load(cached, allow_pickle=False)
            if feat.shape != (len(df), DIMS[name]) or not np.isfinite(feat).all():
                raise ValueError(f"Ozellik onbellegi bozuk: {cached}")
            features[name] = feat
            print(f"{name}: onbellekten {feat.shape}", flush=True)
            del net
            continue
        net.to(device)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(df), cfg.batch_size):
                batch = torch.stack([image_tensor(p, cfg.image_size)
                                     for p in df.path.iloc[start:start+cfg.batch_size]]).to(device)
                chunks.append(net(batch).cpu().numpy().astype(np.float32))
                if start % (cfg.batch_size * 10) == 0:
                    print(f"{name}: {min(start+cfg.batch_size, len(df))}/{len(df)}", flush=True)
        feat = np.concatenate(chunks)
        if feat.shape != (len(df), DIMS[name]) or not np.isfinite(feat).all():
            raise ValueError("CNN ozellik boyutu/degerleri hatali.")
        np.save(cached, feat)
        features[name] = feat
        del net
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return features


def fit_ranking(x, y, cfg):
    """Train-only diagonal NCA: soft komsuluk basarisi, L2 cezasi, Adam.

    MATLAB fscnca/INCA'nin birebir yeniden uretimi degildir. Sinirli ornekli
    diagonal NCA uyarlamasi; ranking ve scaler her CV fold'unda yeniden ogrenilir.
    """
    import torch
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x).astype(np.float32)
    rng = np.random.default_rng(cfg.seed)
    ids = np.arange(len(y))
    if cfg.nca_sample_limit and len(ids) > cfg.nca_sample_limit:
        # Her sinif temsil edilir; ornekleme yalniz bu fold'un egitiminden yapilir.
        chosen = []
        for c in np.unique(y):
            ci = rng.permutation(np.flatnonzero(y == c))
            take = max(2, round(cfg.nca_sample_limit * len(ci) / len(y)))
            chosen.extend(ci[:take])
        ids = np.array(sorted(set(chosen)))
    device = torch_device(cfg.device)
    tx = torch.tensor(z[ids], device=device)
    ty = torch.tensor(np.asarray(y)[ids], device=device)
    torch.manual_seed(cfg.seed)
    d = tx.shape[1]
    logw = torch.nn.Parameter(torch.full((d,), -0.5*math.log(d), device=device))
    optimizer = torch.optim.Adam([logw], lr=cfg.nca_lr)
    same = (ty[:, None] == ty[None, :]).float()
    diagonal = torch.eye(len(ids), device=device, dtype=torch.bool)
    last_loss = None
    for _ in range(cfg.nca_steps):
        optimizer.zero_grad()
        weighted = tx * logw.exp()
        square = (weighted ** 2).sum(dim=1)
        distances = (square[:, None] + square[None, :] - 2*weighted @ weighted.T).clamp_min(0)
        logits = (-distances).masked_fill(diagonal, -torch.inf)
        p = logits.softmax(dim=1)
        success = (p * same).sum(dim=1).mean()
        loss = -success + cfg.nca_regularization * logw.exp().square().sum()
        if not torch.isfinite(loss):
            raise ValueError("NCA optimizasyonu sonlu olmayan kayip uretti.")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            logw.clamp_(-12, 3)
        last_loss = float(loss.detach().cpu())
    importance = logw.detach().exp().square().cpu().numpy()
    importance[np.var(z, axis=0) < 1e-12] = -1
    order = np.argsort(-importance, kind="stable")
    return {"scaler": scaler, "order": order, "nca_loss": last_loss,
            "nca_samples": len(ids), "importance": importance}


def fit_width(widths):
    w = np.asarray(widths, dtype=float)
    measured = np.isfinite(w)
    if not measured.any():
        raise ValueError("Egitimde hic olculmus catlak genisligi yok.")
    median = float(np.median(w[measured]))
    a = np.column_stack([np.log1p(np.where(measured, w, median)), (~measured).astype(float)])
    return {"median": median, "scaler": StandardScaler().fit(a),
            "min": float(w[measured].min()), "max": float(w[measured].max())}


def width_transform(widths, fitted):
    w = np.asarray(widths, dtype=float)
    ok = np.isfinite(w)
    a = np.column_stack([np.log1p(np.where(ok, w, fitted["median"])), (~ok).astype(float)])
    return fitted["scaler"].transform(a).astype(np.float32)


def matrix(x, fitted, count):
    return fitted["scaler"].transform(x)[:, fitted["order"][:count]].astype(np.float32)


def metrics(y, pred, n_classes):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=np.arange(n_classes), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def make_classifier(kind, params):
    if kind == "knn":
        return KNeighborsClassifier(algorithm="brute", n_jobs=1, **params)
    return SVC(class_weight="balanced", probability=False, **params)


def classifier_grid(kind, tune=True):
    if kind == "knn":
        if not tune:
            return [dict(n_neighbors=1, metric="manhattan", weights="uniform")]
        return [dict(n_neighbors=k, metric=m, weights=w)
                for k in (1, 3, 5) for m in ("manhattan", "euclidean")
                for w in ("uniform", "distance")]
    reported = dict(kernel="poly", degree=3, C=1.0, gamma="scale", coef0=1.0)
    if not tune:
        return [reported]
    return [reported] + [dict(kernel="linear", C=c) for c in (.1, 1, 10)] + [
           dict(kernel="rbf", C=c, gamma="scale") for c in (1, 10)]


def select_features_and_tune(x, y, groups, widths, cfg, modes, n_classes):
    folds = inner_folds(y, groups, cfg)
    counts = sorted({min(int(k), x.shape[1]) for k in cfg.feature_counts})
    if not counts or min(counts) < 1:
        raise ValueError("feature_counts pozitif olmali.")
    fold_cache = []
    scores = {k: [] for k in counts}
    for train, valid in folds:
        ranking = fit_ranking(x[train], y[train], cfg)
        a = matrix(x[train], ranking, max(counts))
        b = matrix(x[valid], ranking, max(counts))
        wm = fit_width(widths[train]) if "image_width" in modes else None
        fold_cache.append((train, valid, a, b, wm))
        for k in counts:
            clf = make_classifier("knn", classifier_grid("knn", False)[0])
            clf.fit(a[:, :k], y[train])
            scores[k].append(metrics(y[valid], clf.predict(b[:, :k]), n_classes)["macro_f1"])
    best_k = max(counts, key=lambda k: (np.mean(scores[k]), -k))
    params = {}
    for mode in modes:
        for kind in ("knn", "svm"):
            alternatives = []
            for par in classifier_grid(kind, cfg.tune_classifiers):
                acc = []
                for train, valid, a0, b0, wm in fold_cache:
                    a, b = a0[:, :best_k], b0[:, :best_k]
                    if mode == "image_width":
                        a = np.column_stack([a, width_transform(widths[train], wm)])
                        b = np.column_stack([b, width_transform(widths[valid], wm)])
                    if kind == "knn" and par["n_neighbors"] > len(train):
                        acc = []
                        break
                    clf = make_classifier(kind, par).fit(a, y[train])
                    acc.append(metrics(y[valid], clf.predict(b), n_classes)["macro_f1"])
                if acc:
                    alternatives.append((float(np.mean(acc)), par))
            best = max(alternatives, key=lambda t: t[0])
            params[(mode, kind)] = best[1]
    report = {"counts_cv_macro_f1": {str(k): float(np.mean(v)) for k, v in scores.items()},
              "selected_count": best_k, "inner_folds": len(folds),
              "parameters": {f"{m}/{k}": v for (m, k), v in params.items()}}
    return best_k, params, report


def majority(predictions, n_classes):
    """Esitlikte validasyon siralamasi daha iyi olan uyenin tercihi."""
    votes = np.stack(predictions, axis=1).astype(int)
    counts = np.stack([(votes == c).sum(axis=1) for c in range(n_classes)], axis=1)
    maximum = counts.max(axis=1)
    out = np.zeros(len(votes), dtype=int)
    assigned = np.zeros(len(votes), dtype=bool)
    for column in votes.T:
        choose = (~assigned) & (counts[np.arange(len(votes)), column] == maximum)
        out[choose] = column[choose]
        assigned |= choose
    return out, maximum / votes.shape[1]


def choose_output(base_predictions, y, mode, n_classes):
    order = sorted(base_predictions, key=lambda cid: (
        -metrics(y, base_predictions[cid], n_classes)["macro_f1"],
        -metrics(y, base_predictions[cid], n_classes)["accuracy"], cid))
    candidates = []
    for cid in order:
        candidates.append({"id": cid, "mode": mode, "kind": "single", "members": [cid],
                           **metrics(y, base_predictions[cid], n_classes)})
    for k in range(3, len(order)+1):
        selected = order[:k]
        pred, _ = majority([base_predictions[c] for c in selected], n_classes)
        candidates.append({"id": f"{mode}/vote_top{k}", "mode": mode,
                           "kind": "vote", "members": selected,
                           **metrics(y, pred, n_classes)})
    candidates.sort(key=lambda r: (-r["macro_f1"], -r["accuracy"], len(r["members"]), r["id"]))
    return candidates[0], candidates


def candidate_predict(candidate, features, widths=None):
    x = np.concatenate([features[p] for p in candidate["parts"]], axis=1)
    x = matrix(x, candidate["ranking"], candidate["count"])
    if candidate["mode"] == "image_width":
        if widths is None:
            raise ValueError("Bu model catlak genisligi girdisi istiyor.")
        x = np.column_stack([x, width_transform(widths, candidate["width_model"])])
    return candidate["classifier"].predict(x).astype(int)


def type_target(frame, label, complete):
    """Acik olumsuz notu pozitif etiket yapmaz; bos tip notu bilinmiyordur."""
    result = []
    for _, row in frame.iterrows():
        pos = row["hasar_tipi"]
        neg = row.get("hasar_tipi_negatif")
        if label in (pos or []):
            result.append(1)
        elif label in (neg or []):
            result.append(0)
        elif complete and pos is not None:
            result.append(0)
        else:
            result.append(-1)
    return np.array(result, dtype=int)


def fit_type_models(features, df, split, cfg):
    tr = split["train"]
    if not cfg.train_damage_types or len(tr) < 2:
        return None, {"status": "egitilemedi", "reason": "Bilinen hasar tipi ornekleri yok/yetersiz."}
    vocabulary = sorted({t for i in tr for t in (df.hasar_tipi.iloc[i] or [])})
    x = np.concatenate([features[p] for p in BACKBONES], axis=1)
    scaler = StandardScaler().fit(x[tr])
    z = scaler.transform(x[tr])
    models, skipped = {}, {}
    for t in vocabulary:
        all_targets = type_target(df.iloc[tr], t, cfg.type_labels_complete)
        known = all_targets >= 0
        target = all_targets[known]
        pos, neg = int(target.sum()), int((1-target).sum())
        if min(pos, neg) < cfg.min_type_examples:
            skipped[t] = {"positive": pos, "negative": neg, "reason": "En az min_type_examples pozitif ve negatif ornek gerekli."}
            continue
        clf = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                 max_iter=1000, random_state=cfg.seed).fit(z[known], target)
        models[t] = clf
    pack = {"scaler": scaler, "models": models, "threshold": .5, "skipped": skipped,
            "uses_width": False, "unknown_is_negative": False,
            "type_labels_complete": cfg.type_labels_complete}
    return pack, {"status": "egitildi" if models else "egitilemedi",
                  "trained_labels": sorted(models), "skipped": skipped,
                  "threshold": .5, "scores_are_calibrated": False,
                  "type_labels_complete": cfg.type_labels_complete,
                  "unlisted_types_are_negative_only_in_known_complete_rows": cfg.type_labels_complete}


def predict_types(pack, features):
    n = len(next(iter(features.values())))
    if not pack or not pack["models"]:
        return [dict(types=[], scores={}, status="hasar_tipi_modeli_egitilmedi") for _ in range(n)]
    x = pack["scaler"].transform(np.concatenate([features[p] for p in BACKBONES], axis=1))
    scores = {label: clf.predict_proba(x)[:, 1] for label, clf in pack["models"].items()}
    out = []
    for i in range(n):
        selected = [t for t, values in scores.items() if values[i] >= pack["threshold"]]
        status = "tahmin" if selected else "belirsiz"
        if "hasar_yok" in selected and len(selected) > 1:
            status = "celiskili_tip_tahmini"
        out.append(dict(types=selected, scores={t: float(v[i]) for t, v in scores.items()}, status=status))
    return out


def type_metrics(pack, features, frame):
    if not pack or not pack["models"]:
        return {"status": "not_evaluated"}
    predictions = predict_types(pack, features)
    actual = [t for t in frame.hasar_tipi if t is not None]
    report = {}
    for label in pack["models"]:
        targets = type_target(frame, label, pack.get("type_labels_complete", True))
        known = targets >= 0
        a = targets[known]
        p = np.array([label in t["types"] for t in predictions])[known]
        report[label] = {"f1": float(f1_score(a, p, zero_division=0)) if len(a) else None,
                         "positives": int(sum(a)), "count": len(a)}
    unknown_labels = sorted({t for types in actual for t in types} - set(pack["models"]))
    return {"status": "evaluated", "per_type": report, "untrained_types_in_evaluation": unknown_labels}


def train_from_features(features, df, labels, split, cfg, output):
    """Siniflandirici egitimi. Test ozellikleri model seciminde kullanilmaz."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tr, va = split["train"], split["valid"]
    y = df.target.to_numpy(dtype=int)
    widths = df.catlak_genisligi_mm.to_numpy(dtype=float)
    modes = [cfg.primary_mode]
    if cfg.compare_image_only and cfg.primary_mode != "image_only":
        modes.insert(0, "image_only")
    if not set(modes) <= {"image_only", "image_width"}:
        raise ValueError("primary_mode image_only veya image_width olmali.")
    all_models, all_results, selections, selection_logs = {}, [], {}, {}
    val_predictions = {m: {} for m in modes}
    width_model = fit_width(widths[tr]) if "image_width" in modes else None
    for j, parts in enumerate(COMBINATIONS, 1):
        print(f"Temsil {j}/7: {' + '.join(parts)}; fold icinde NCA ve kNN/SVM secimi", flush=True)
        x = np.concatenate([features[p] for p in parts], axis=1)
        count, params, log = select_features_and_tune(x[tr], y[tr], df.group.to_numpy()[tr],
                                 widths[tr], cfg, modes, len(labels))
        ranking = fit_ranking(x[tr], y[tr], cfg)
        selection_logs[f"F{j}"] = log
        a0, b0 = matrix(x[tr], ranking, count), matrix(x[va], ranking, count)
        for mode in modes:
            a, b = a0, b0
            if mode == "image_width":
                a = np.column_stack([a, width_transform(widths[tr], width_model)])
                b = np.column_stack([b, width_transform(widths[va], width_model)])
            for kind in ("knn", "svm"):
                cid = f"{mode}/F{j}_{kind}"
                clf = make_classifier(kind, params[(mode, kind)]).fit(a, y[tr])
                pred = clf.predict(b).astype(int)
                all_models[cid] = {"parts": parts, "ranking": ranking, "count": count,
                                   "mode": mode, "width_model": width_model,
                                   "classifier": clf}
                val_predictions[mode][cid] = pred
        dump_json(output / "feature_selection.json", selection_logs)
    for mode in modes:
        winner, candidates = choose_output(val_predictions[mode], y[va], mode, len(labels))
        selections[mode] = winner
        all_results.extend(candidates)
    winner = selections[cfg.primary_mode]
    types, type_info = fit_type_models(features, df, split, cfg)
    payload = {"version": VERSION, "labels": labels, "config": asdict(cfg),
               "models": {cid: all_models[cid] for cid in winner["members"]},
               "selection": winner, "types": types, "type_training": type_info,
               "split_level": "building" if df.bina_id.str.len().gt(0).any() else "image",
               "has_reject_examples": REJECT in labels,
               "width_summary": width_model if cfg.primary_mode == "image_width" else None}
    table = pd.DataFrame([{**r, "members": ";".join(r["members"])} for r in all_results])
    table.to_csv(output / "validation_comparison.csv", index=False, encoding="utf-8-sig")
    dump_json(output / "selected_model.json", winner)
    dump_json(output / "type_training.json", type_info)
    dump_json(output / "mode_comparison.json", selections)
    val_feats = {k: v[va] for k, v in features.items()}
    pred, _ = predict_features(payload, val_feats, widths[va])
    save_evaluation(output, "validation", y[va], pred, labels)
    dump_json(output / "validation_type_metrics.json", type_metrics(types, val_feats, df.iloc[va]))
    # Width-only baseline: ayni train/valid/test, gercek girdinin etkisini incelemek icin.
    if width_model is not None:
        width_clf = LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=cfg.seed)
        width_clf.fit(width_transform(widths[tr], width_model), y[tr])
        wp = width_clf.predict(width_transform(widths[va], width_model))
        dump_json(output / "width_only_validation.json", metrics(y[va], wp, len(labels)))
    joblib.dump(payload, output / "classifier.joblib", compress=3)
    return payload


def predict_features(payload, features, widths=None):
    members = payload["selection"]["members"]
    predictions = [candidate_predict(payload["models"][cid], features, widths) for cid in members]
    return majority(predictions, len(payload["labels"]))


def decision(grade, types):
    """Testte ve dis uygulamada ayni cekimser kalma kurali uygulanir."""
    if grade == REJECT:
        return None, "degerlendirilemez"
    if types["types"] == ["siva_catlagi"] or types["status"] == "celiskili_tip_tahmini":
        return None, "muhendis_incelemesi_gerekli"
    return grade, "arastirma_tahmini"


def deployment_evaluation(payload, features, widths, actual_labels):
    pred, agreement = predict_features(payload, features, widths)
    types = predict_types(payload["types"], features)
    decisions = [decision(payload["labels"][int(p)], t) for p, t in zip(pred, types)]
    accepted = np.array([d[0] is not None for d in decisions])
    structural = np.array([a != REJECT for a in actual_labels])
    right = np.array([d[0] == a for d, a in zip(decisions, actual_labels)])
    report = {
        "count": len(pred), "graded_count": int(accepted.sum()),
        "abstained_count": int((~accepted).sum()), "coverage": float(accepted.mean()),
        "accuracy_among_graded": float(right[accepted].mean()) if accepted.any() else None,
        "structural_count": int(structural.sum()),
        "correct_and_graded_fraction_of_structural": float(right[structural].mean()) if structural.any() else None,
        "unsuitable_count": int((~structural).sum()),
        "unsuitable_images_given_a_grade": int((~structural & accepted).sum()),
        "note": "Ham siniflandirici skorlari test_metrics.json; bu rapor cekimser kalma kuralini da uygular.",
    }
    return report, decisions, types, pred, agreement


def save_evaluation(output, name, actual, pred, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report = metrics(actual, pred, len(labels))
    report["per_class"] = classification_report(actual, pred, labels=np.arange(len(labels)),
                    target_names=labels, output_dict=True, zero_division=0)
    report["count"] = len(actual)
    dump_json(Path(output) / f"{name}_metrics.json", report)
    cm = confusion_matrix(actual, pred, labels=np.arange(len(labels)))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(Path(output)/f"{name}_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    tick_labels = ["Degerlendirilemez" if t == REJECT else t for t in labels]
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=tick_labels, yticklabels=tick_labels, xlabel="Tahmin", ylabel="Gercek",
           title=f"{name} | macro-F1 {report['macro_f1']:.3f}")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(Path(output)/f"{name}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return report


def package_model(run_dir, cfg, weights_dir, notes):
    run_dir = Path(run_dir)
    deploy = run_dir / "model_package"
    deploy.mkdir(exist_ok=True)
    shutil.copy2(run_dir/"classifier.joblib", deploy/"classifier.joblib")
    shutil.copy2(Path(__file__), deploy/"ce491_yol1.py")
    (deploy/"backbones").mkdir(exist_ok=True)
    # Hasar tipi modeli uc omurganin ozelliklerini kullanir; paket ucunu de saklar.
    weight_hashes = {}
    for name in BACKBONES:
        src = Path(weights_dir)/f"{name}.pt"
        dst = deploy/"backbones"/src.name
        shutil.copy2(src, dst)
        weight_hashes[name] = sha_file(dst)
    versions = {}
    for name in ("torch", "torchvision", "numpy", "pandas", "scikit-learn", "scipy", "Pillow", "joblib", "openpyxl", "matplotlib"):
        versions[name] = importlib.metadata.version(name)
    # +cpu/+cuXXX yerel wheel etiketleri PyPI'da bulunmayabilir.
    (deploy/"requirements.txt").write_text("\n".join(f"{k}=={v.split('+')[0]}" for k,v in versions.items())+"\n")
    dump_json(deploy/"metadata.json", {"version": VERSION, "config": asdict(cfg), "versions": versions,
              "backbone_sha256": weight_hashes, "warnings": notes,
              "paper_doi": "10.1016/j.ssci.2026.107236", "exact_paper_reproduction": False,
              "grade_inputs": ["image", "measured_crack_width_mm"] if cfg.primary_mode == "image_width" else ["image"],
              "type_input": "image_only", "type_is_input_to_grade": False,
              "model_selection_data": "validation_only", "cnn_finetuned": False,
              "confidence_calibrated": False})
    report_dir = deploy/"reports"
    report_dir.mkdir(exist_ok=True)
    for p in run_dir.iterdir():
        if p.is_file() and p.suffix in {".json", ".csv", ".png"}:
            shutil.copy2(p, report_dir/p.name)
    (deploy/"predict.py").write_text('from ce491_yol1 import predict_cli\nif __name__ == "__main__":\n    predict_cli()\n')
    (deploy/"README_TR.txt").write_text(
       "CE491 Yol 1 egitilmis model\n"
       "Kurulum: python -m pip install -r requirements.txt\n"
       + ("Tahmin: python predict.py --image fotograf.jpg --width-mm 1.2\n"
          "Girdi fotograf ve olculmus mm genisliktir.\n" if cfg.primary_mode == "image_width" else
          "Tahmin: python predict.py --image fotograf.jpg\n"
          "Bu model yalniz fotograf kullanir; genislik ve tip notu modele girdi degildir.\n") +
       "CNN'ler sabit ImageNet ozellik cikaricilaridir; classifier.joblib sizin verinizle egitilmistir.\n"
       "Oy orani dogruluk olasiligi degildir; guven puanlari kalibre edilmemistir.\n"
       "Resmi bina hasar sinifi veya guvenli kullanim karari uretmez.\n"
       "Ham fotograflar pakette yoktur; kNN kullaniliyorsa egitim ozellikleri ve etiketleri modelde saklanir.\n"
       "Yalniz kendi urettiginiz/guvendiginiz joblib model paketini yukleyin.\n",
       encoding="utf-8")
    archive = shutil.make_archive(str(run_dir/"CE491_Yol1_Egitilmis_Model"), "zip", deploy)
    return Path(archive)


def run_training(table, images, output_root, cfg=None, extra_reports_dir=None):
    cfg = cfg or Config()
    if cfg.nca_steps < 1 or cfg.batch_size < 1 or cfg.cv_folds < 2:
        raise ValueError("NCA adimi/batch pozitif; cv_folds en az 2 olmali.")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run = root/(time.strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    run.mkdir()
    dump_json(run/"config.json", asdict(cfg))
    try:
        image_root = Path(images)
        if image_root.suffix.lower() == ".zip":
            image_root = safe_extract(image_root, run/"images_unpacked", cfg.max_zip_gb)
        df, labels, notes = prepare_data(table, image_root, cfg, report_dir=run)
        inventory = df.attrs.get("image_inventory", {})
        dump_json(run/"image_inventory.json", inventory)
        print(f"Etiketli: {len(df)}; kullanilmayan fazla goruntu: {len(inventory.get('unused_files', []))}", flush=True)
        if extra_reports_dir:
            for p in Path(extra_reports_dir).iterdir():
                if p.is_file() and p.suffix in {".json", ".csv", ".md"}:
                    shutil.copy2(p, run/p.name)
        split = split_data(df, cfg)
        assignments = np.empty(len(df), dtype=object)
        for s, ix in split.items():
            assignments[ix] = s
        manifest = df.drop(columns=["path", "target"]).copy()
        manifest["split"] = assignments
        manifest["hasar_tipi"] = manifest.hasar_tipi.apply(lambda t: ";".join(t) if t is not None else "")
        manifest["hasar_tipi_negatif"] = manifest.hasar_tipi_negatif.apply(lambda t: ";".join(t) if t is not None else "")
        manifest.to_csv(run/"data_manifest.csv", index=False, encoding="utf-8-sig")
        counts = pd.crosstab(df.hasar_sinifi, assignments).reindex(labels, fill_value=0)
        counts.to_csv(run/"class_counts.csv", encoding="utf-8-sig")
        print(counts.to_string(), flush=True)
        for note in notes:
            print("NOT:", note, flush=True)
        dump_json(run/"data_audit.json", {"images": len(df), "classes": labels,
                 "unique_pixel_images": int(df.image_hash.nunique()),
                 "duplicate_records_retained": inventory["duplicate_records_retained"],
                 "missing_images_skipped": inventory["missing_images_skipped"],
                 "warnings": notes, "split_level": "building_and_identical_image" if df.bina_id.str.len().gt(0).any() else "identical_image"})
        weights = root/"pretrained_backbones"
        feats = extract_features(df, cfg, root/"feature_cache", weights)
        payload = train_from_features(feats, df, labels, split, cfg, run)
        # Kazanan dondurulduktan sonra test sadece bir kez degerlendirilir.
        te = split["test"]
        test_features = {k: v[te] for k, v in feats.items()}
        deployed, decisions, type_preds, test_pred, agreement = deployment_evaluation(
            payload, test_features, df.catlak_genisligi_mm.to_numpy()[te],
            df.hasar_sinifi.iloc[te].tolist())
        test_report = save_evaluation(run, "test", df.target.to_numpy()[te], test_pred, labels)
        test_hashes = df.image_hash.iloc[te]
        # Ayni goruntunun kopya sayisi ek raporda toplam agirligi artirmasin.
        test_weights = (1.0 / test_hashes.map(test_hashes.value_counts())).to_numpy()
        test_y = df.target.to_numpy()[te]
        dump_json(run/"test_unique_image_weighted_metrics.json", {
            "records": len(te), "unique_images": int(test_hashes.nunique()),
            "weighting": "Each image hash has total weight 1; every record is still evaluated",
            "accuracy": float(accuracy_score(test_y, test_pred, sample_weight=test_weights)),
            "macro_f1": float(f1_score(test_y, test_pred, labels=np.arange(len(labels)),
                                average="macro", zero_division=0, sample_weight=test_weights))})
        dump_json(run/"test_deployment_metrics.json", deployed)
        dump_json(run/"test_type_metrics.json", type_metrics(payload["types"], test_features, df.iloc[te]))
        pd.DataFrame({"foto_id": df.foto_id.iloc[te].to_numpy(), "gercek": df.hasar_sinifi.iloc[te].to_numpy(),
                      "ham_tahmin": [labels[k] for k in test_pred],
                      "uygulama_sinifi": [d[0] for d in decisions],
                      "uygulama_durumu": [d[1] for d in decisions],
                      "tahmin_edilen_tipler": [";".join(t["types"]) for t in type_preds],
                      "uye_oy_orani": agreement}).to_csv(
                         run/"test_predictions.csv", index=False, encoding="utf-8-sig")
        archive = package_model(run, cfg, weights, notes)
        print(f"\nBitti. Secilen: {payload['selection']['id']}", flush=True)
        print(f"TEST macro-F1={test_report['macro_f1']:.3f}, accuracy={test_report['accuracy']:.3f}", flush=True)
        print(f"Model paketi: {archive}", flush=True)
        return {"run_dir": str(run), "model_dir": str(run/"model_package"),
                "zip_path": str(archive), "test": test_report, "selected": payload["selection"]}
    except Exception as exc:
        dump_json(run/"FAILED.json", {"error": str(exc), "training_completed": False})
        raise


class Predictor:
    """Paketi bir kez yukle; predict(image, width_mm) ile tekrar kullan."""
    def __init__(self, model_dir, device="auto"):
        import torch
        self.root = Path(model_dir)
        self.payload = joblib.load(self.root/"classifier.joblib")
        self.cfg = self.payload["config"]
        self.device = torch_device(device)
        self.networks = {}
        needed = set(p for c in self.payload["models"].values() for p in c["parts"])
        if self.payload["types"] and self.payload["types"]["models"]:
            needed.update(BACKBONES)
        for name in BACKBONES:
            if name in needed:
                self.networks[name] = backbone(name, state_path=self.root/"backbones"/f"{name}.pt").to(self.device)

    def predict(self, image_path, width_mm=None):
        import torch
        requires_width = self.cfg["primary_mode"] == "image_width"
        if requires_width:
            w = parse_width(width_mm, self.cfg["allow_missing_width"])
        else:
            w = float("nan") if width_mm is None else parse_width(width_mm)
        tensor = image_tensor(image_path, self.cfg["image_size"]).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = {name: model(tensor).cpu().numpy() for name, model in self.networks.items()}
        pred, agreement = predict_features(self.payload, features, np.array([w]))
        grade = self.payload["labels"][int(pred[0])]
        types = predict_types(self.payload["types"], features)[0]
        notes = []
        if not requires_width and width_mm is not None:
            notes.append("Bu model yalniz fotografla egitildi; girilen genislik tahminde kullanilmadi.")
        if not self.payload["has_reject_examples"]:
            notes.append("Uygunsuz/siva goruntulerini reddeden sinif egitimde yok.")
        if self.payload["split_level"] != "building":
            notes.append("Bagimsiz yeni binalarda basari dogrulanmadi; veri bolmesi fotograf bazinda.")
        wm = self.payload.get("width_summary")
        if requires_width and not np.isfinite(w):
            notes.append("Genislik eksik: egitim medyani ve eksiklik gostergesi kullanildi.")
        elif wm and (w < wm["min"] or w > wm["max"]):
            notes.append("Genislik egitimdeki olculmus deger araligi disinda.")
        grade, status = decision(grade, types)
        if status == "muhendis_incelemesi_gerekli":
            notes.append("Goruntu uygunlugu/hasar tipi ile sinif tahmini arasinda belirsizlik var.")
        return {"hasar_sinifi": grade, "durum": status,
                "hasar_tipleri": types["types"], "hasar_tipi_durumu": types["status"],
                "hasar_tipi_puanlari": types["scores"],
                "girilen_genislik_mm": float(w) if np.isfinite(w) else None,
                "genislik_modelde_kullanildi": requires_width,
                "uye_oy_orani": float(agreement[0]) if len(self.payload["selection"]["members"]) > 1 else None,
                "oy_orani_dogruluk_olasiligi_degil": True, "notlar": notes}


def predict_cli():
    parser = argparse.ArgumentParser(description="CE491 Yol 1 egitilmis modelle tahmin")
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--image", required=True)
    parser.add_argument("--width-mm", type=float)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(Predictor(args.model_dir, args.device).predict(args.image, args.width_mm),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CE491 Yol 1 egitimi")
    parser.add_argument("--excel", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_training(args.excel, args.images, args.output)
