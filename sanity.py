"""Yerel saglama testi — LAPTOPTA calistirilir, Flower KULLANMAZ.

Amac: Modelin ve verinin tek makinede ogrenip ogrenmedigini gormek.
Ogrenirse sorun FL ayarlarindadir (lr, round basina adim sayisi).
Ogrenmezse sorun model/veri/gorev zorlugundadir.

Kullanim:
    python sanity_local.py
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# task.py'yi projeden import et
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from pytorchexample.task import Net, ShardDataset  # noqa: E402

SHARD_DIR = r"C:\Users\eness\Desktop\flower\staj\fishlens_shards_64"
EPOCHS = 8
BATCH_SIZE = 32


def load_all():
    """Tum shard'lari birlestirir (tek makinede merkezi egitim icin)."""
    tr_i, tr_l, va_i, va_l = [], [], [], []
    for pid in range(5):
        with np.load(os.path.join(SHARD_DIR, f"shard_{pid}.npz")) as d:
            tr_i.append(d["train_images"])
            tr_l.append(d["train_labels"])
            va_i.append(d["val_images"])
            va_l.append(d["val_labels"])
    train = ShardDataset(np.concatenate(tr_i), np.concatenate(tr_l))
    val = ShardDataset(np.concatenate(va_i), np.concatenate(va_l))
    return train, val


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    preds = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["img"].to(device))
            p = out.argmax(1).cpu()
            preds.append(p)
            correct += (p == batch["label"]).sum().item()
    preds = torch.cat(preds)
    n_unique = len(torch.unique(preds))
    return correct / len(loader.dataset), n_unique


def run(name, optimizer_fn, train_ds, val_ds, device):
    torch.manual_seed(42)
    model = Net().to(device)
    opt = optimizer_fn(model.parameters())
    crit = torch.nn.CrossEntropyLoss()
    tl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(val_ds, batch_size=64)

    print(f"\n=== {name} ===")
    for ep in range(EPOCHS):
        model.train()
        total = 0.0
        for batch in tl:
            opt.zero_grad()
            loss = crit(model(batch["img"].to(device)),
                        batch["label"].to(device))
            loss.backward()
            opt.step()
            total += loss.item()
        acc, nuniq = evaluate(model, vl, device)
        print(f"  epoch {ep+1}: loss={total/len(tl):.4f}  "
              f"val_acc={acc:.4f}  farkli_tahmin={nuniq}/11")


def main():
    device = torch.device("cpu")
    train_ds, val_ds = load_all()
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")

    labels = np.asarray(val_ds.labels)
    vals, counts = np.unique(labels, return_counts=True)
    print(f"val cogunluk sinifi orani: {counts.max()/len(labels):.4f}")

    run("SGD lr=0.05 momentum=0.9 (mevcut FL ayari)",
        lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
        train_ds, val_ds, device)

    run("SGD lr=0.01 momentum=0.9",
        lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
        train_ds, val_ds, device)

    run("Adam lr=0.001",
        lambda p: torch.optim.Adam(p, lr=0.001),
        train_ds, val_ds, device)


if __name__ == "__main__":
    main()