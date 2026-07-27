"""CIFAR-10'u 5 parcaya bolup .npz olarak kaydeder (LAPTOPTA calistirilir).

Kullanim:
    python make_shards.py

Cikti (shards/ klasoru):
    shard_0.npz ... shard_4.npz   -> her biri 10000 egitim ornegi (%20)
    test_full.npz                 -> 10000 ornekli tam test seti (sadece head icin)

Her .npz icinde:
    images: uint8, sekil (N, 32, 32, 3)
    labels: int64, sekil (N,)
"""

import os

import numpy as np
from torchvision.datasets import CIFAR10

# Indirilmis CIFAR-10'un bulundugu klasor (icinde cifar-10-batches-py olmali)
DATA_ROOT = r"C:\Users\eness\Desktop\flower\staj\cifar_data"
OUT_DIR = r"C:\Users\eness\Desktop\flower\staj\shards"
NUM_PARTITIONS = 5


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # transform=None -> ham PIL/numpy veri, donusumler cihazda uygulanacak
    train_set = CIFAR10(root=DATA_ROOT, train=True, download=False)
    test_set = CIFAR10(root=DATA_ROOT, train=False, download=False)

    # torchvision .data -> uint8 ndarray (N, 32, 32, 3), .targets -> list
    train_images = np.asarray(train_set.data, dtype=np.uint8)
    train_labels = np.asarray(train_set.targets, dtype=np.int64)
    total = len(train_labels)
    print(f"Toplam egitim ornegi: {total}")

    per = total // NUM_PARTITIONS
    for pid in range(NUM_PARTITIONS):
        start = pid * per
        end = total if pid == NUM_PARTITIONS - 1 else start + per
        path = os.path.join(OUT_DIR, f"shard_{pid}.npz")
        np.savez(
            path,
            images=train_images[start:end],
            labels=train_labels[start:end],
        )
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"shard_{pid}.npz  ornek={end - start}  [{start}:{end}]  {size_mb:.1f} MB")

    # Sunucu tarafi (centralized) degerlendirme icin tam test seti
    test_path = os.path.join(OUT_DIR, "test_full.npz")
    np.savez(
        test_path,
        images=np.asarray(test_set.data, dtype=np.uint8),
        labels=np.asarray(test_set.targets, dtype=np.int64),
    )
    size_mb = os.path.getsize(test_path) / (1024 * 1024)
    print(f"test_full.npz  ornek={len(test_set.targets)}  {size_mb:.1f} MB")
    print(f"\nTamamlandi -> {OUT_DIR}")


if __name__ == "__main__":
    main()