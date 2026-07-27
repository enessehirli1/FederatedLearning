"""fishlens -> AGIRLIKLI .npz shard uretici (LAPTOPTA calistirilir).

Nesne tespiti verisini SINIFLANDIRMA verisine indirger.
Kaynak-bazli bolme yapar (augmente varyasyonlar ayni split'te -> sizinti yok).
Shard boyutlari cihaz gucune gore ORANTILI dagitilir.

Neden agirlikli: FedAvg zaten `num-examples` ile agirlikli ortalama alir,
yani esit olmayan shard'lar matematiksel olarak dogru islenir. Yavas cihaza
az veri vermek round suresini dengeler ve Pi Zero'da surec birikmesini
(swap thrashing) onler.

Yeni cihaz eklemek: PARTITION_WEIGHTS listesine bir satir ekle, scripti
tekrar calistir, shard'lari yeniden dagit.

Kullanim:
    pip install pillow numpy
    python make_fishlens_shards.py
"""

import collections
import io
import json
import os
import random
import zipfile

import numpy as np
from PIL import Image

RAW_DIR = r"C:\Users\eness\Desktop\flower\staj\fishlens_raw\data"
OUT_DIR = r"C:\Users\eness\Desktop\flower\staj\fishlens_shards_128"
IMG_SIZE = 128
SEED = 42

VAL_FRAC = 0.10
TEST_FRAC = 0.10

# partition-id sirasiyla cihaz agirliklari.
# Agirlik = cihazin islem kapasitesi (goreli). Toplam onemli degil, oran onemli.
#   1.00 -> Pi 5      (4x2.4GHz Cortex-A76, 16GB)
#   0.40 -> Pi 3      (4x1.2GHz Cortex-A53, 1GB)
#   0.20 -> Pi Zero 2W(4x1.0GHz Cortex-A53, 512MB - swap sinirinda)
PARTITION_WEIGHTS = [
    ("pi5-head",       1.00),   # partition-id 0
    ("pi5-worker1",    1.00),   # partition-id 1
    ("pi5-worker2",    1.00),   # partition-id 2
    ("pi3-worker1",    0.40),   # partition-id 3
    ("pizero-worker1", 0.20),   # partition-id 4
]

CATEGORIES = [
    "aeromonas septicemia",
    "columnaris disease",
    "edwardsiella ictaluri -bacterial red disease-",
    "epizootic ulcerative syndrome -eus-",
    "flavobacterium -bacterial gill disease-",
    "fungal disease -saprolegniasis-",
    "healthy fish",
    "ichthyophthirius -white spots-",
    "parasitic disease",
    "streptococcus",
    "tilapia lake virus -tilv-",
]


def source_key(filename: str) -> str:
    """Roboflow dosya adi: <kaynak>_jpg.rf.<hash>.jpg -> <kaynak>_jpg"""
    return filename.split(".rf.")[0]


def collect_metadata():
    records = []
    skipped = 0
    for split in ("train", "valid", "test"):
        path = os.path.join(RAW_DIR, f"{split}.zip")
        with zipfile.ZipFile(path) as z:
            ann = json.loads(z.read("_annotations.coco.json"))
            img_cat = {a["image_id"]: a["category_id"] for a in ann["annotations"]}
            for im in ann["images"]:
                cat = img_cat.get(im["id"])
                if cat is None:
                    skipped += 1
                    continue
                fn = im["file_name"]
                records.append((split, fn, cat, source_key(fn)))
    print(f"Toplam goruntu: {len(records)}  (anotasyonsuz atlanan: {skipped})")
    return records


def assign_sources(records):
    sources = sorted({r[3] for r in records})
    rng = random.Random(SEED)
    rng.shuffle(sources)

    n = len(sources)
    n_val = int(n * VAL_FRAC)
    n_test = int(n * TEST_FRAC)

    assignment = {}
    for s in sources[:n_val]:
        assignment[s] = "val"
    for s in sources[n_val:n_val + n_test]:
        assignment[s] = "test"
    for s in sources[n_val + n_test:]:
        assignment[s] = "train"

    print(f"Kaynak goruntu sayisi: {n}")
    print(f"Kaynak dagilimi: {dict(collections.Counter(assignment.values()))}")
    return assignment


def load_images(records, assignment):
    buckets = {"train": [], "val": [], "test": []}
    by_zip = collections.defaultdict(list)
    for split_zip, fn, cat, src in records:
        by_zip[split_zip].append((fn, cat, src))

    for split_zip, items in by_zip.items():
        path = os.path.join(RAW_DIR, f"{split_zip}.zip")
        print(f"Okunuyor: {split_zip}.zip ({len(items)} goruntu)")
        with zipfile.ZipFile(path) as z:
            for i, (fn, cat, src) in enumerate(items):
                if i and i % 1000 == 0:
                    print(f"  {i}/{len(items)}")
                with z.open(fn) as f:
                    img = Image.open(io.BytesIO(f.read())).convert("RGB")
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                buckets[assignment[src]].append(
                    (np.asarray(img, dtype=np.uint8), cat))
    return buckets


def to_arrays(items):
    if not items:
        return (np.zeros((0, IMG_SIZE, IMG_SIZE, 3), np.uint8),
                np.zeros((0,), np.int64))
    return (np.stack([x[0] for x in items]),
            np.asarray([x[1] for x in items], dtype=np.int64))


def weighted_bounds(total: int, weights):
    """Agirliklara gore [(start, end), ...] sinirlari uretir."""
    wsum = sum(weights)
    bounds, start = [], 0
    for i, w in enumerate(weights):
        if i == len(weights) - 1:
            end = total  # son partition kalani alir
        else:
            end = start + int(round(total * w / wsum))
        bounds.append((start, end))
        start = end
    return bounds


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    records = collect_metadata()
    assignment = assign_sources(records)
    buckets = load_images(records, assignment)

    for name, items in buckets.items():
        dist = collections.Counter(c for _, c in items)
        print(f"\n{name}: {len(items)} goruntu")
        print(f"  sinif dagilimi: {dict(sorted(dist.items()))}")

    rng = np.random.default_rng(SEED)
    tr_img, tr_lab = to_arrays(buckets["train"])
    va_img, va_lab = to_arrays(buckets["val"])
    te_img, te_lab = to_arrays(buckets["test"])

    p = rng.permutation(len(tr_lab))
    tr_img, tr_lab = tr_img[p], tr_lab[p]
    p = rng.permutation(len(va_lab))
    va_img, va_lab = va_img[p], va_lab[p]

    weights = [w for _, w in PARTITION_WEIGHTS]
    tr_bounds = weighted_bounds(len(tr_lab), weights)
    va_bounds = weighted_bounds(len(va_lab), weights)

    print()
    for pid, (device, w) in enumerate(PARTITION_WEIGHTS):
        ts, te_ = tr_bounds[pid]
        vs, ve = va_bounds[pid]
        path = os.path.join(OUT_DIR, f"shard_{pid}.npz")
        np.savez(
            path,
            train_images=tr_img[ts:te_], train_labels=tr_lab[ts:te_],
            val_images=va_img[vs:ve], val_labels=va_lab[vs:ve],
        )
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"shard_{pid}.npz  {device:16s} agirlik={w:.2f}  "
              f"train={te_ - ts:5d}  val={ve - vs:4d}  {mb:5.1f} MB")

    test_path = os.path.join(OUT_DIR, "test_full.npz")
    np.savez(test_path, images=te_img, labels=te_lab)
    mb = os.path.getsize(test_path) / (1024 * 1024)
    print(f"test_full.npz  {len(te_lab)} goruntu  {mb:.1f} MB  (LAPTOPTA kalir)")

    with open(os.path.join(OUT_DIR, "categories.json"), "w", encoding="utf-8") as f:
        json.dump(CATEGORIES, f, ensure_ascii=False, indent=2)

    print(f"\nTamamlandi -> {OUT_DIR}")


if __name__ == "__main__":
    main()