"""Yerel FedAvg simulatoru (genisletilmis) — LAPTOPTA calistirilir.

Onceki kosudan cikan dersler:
  - SqueezeNet icin lr=0.005, lr=0.01'den cok daha iyi (BatchNorm yok)
  - 6 round yetmedi, en iyi aday (D) hala tirmaniyordu -> 15 round
  - Onceden egitmenin katkisi izole edilemedi -> B'yi de dogru lr ile kosuyoruz

Bu kosu:
  - En umut verici ayarlari 15 round kosar, PLATOYU bulur
  - Her senaryonun EN IYI round'unu ve degerini raporlar (erken durdurma icin)
  - Onceden egitilmis vs sifirdan farkini AYNI (dogru) lr'de olcer

Kullanim:
    python fedavg_sim_squeeze2.py
"""

import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SHARD_DIR = r"C:\Users\eness\Desktop\flower\staj\fishlens_shards_128"
NUM_CLIENTS = 5
NUM_CLASSES = 11
ROUNDS = 15
LOCAL_EPOCHS = 2

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class ShardDataset(Dataset):
    def __init__(self, images, labels, imagenet_norm=False, augment=False):
        self.images, self.labels = images, labels
        self.imagenet_norm = imagenet_norm
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).contiguous().float()
        img = img.div_(255.0)
        if self.imagenet_norm:
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
        else:
            img = img.sub_(0.5).div_(0.5)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[1])
        return {"img": img, "label": int(self.labels[idx])}


def make_squeezenet(pretrained: bool, num_classes=NUM_CLASSES):
    from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1
    w = SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
    m = squeezenet1_1(weights=w)
    m.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
    m.num_classes = num_classes
    return m


def load_shards(imagenet_norm, augment):
    clients, val_i, val_l = [], [], []
    for pid in range(NUM_CLIENTS):
        with np.load(os.path.join(SHARD_DIR, f"shard_{pid}.npz")) as d:
            clients.append(ShardDataset(d["train_images"], d["train_labels"],
                                        imagenet_norm, augment))
            val_i.append(d["val_images"])
            val_l.append(d["val_labels"])
    val = ShardDataset(np.concatenate(val_i), np.concatenate(val_l), imagenet_norm)
    return clients, val


def local_train(model, dataset, epochs, lr, batch_size, wd):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    total, steps = 0.0, 0
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            loss = crit(model(batch["img"]), batch["label"])
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
    return total / max(steps, 1)


def fedavg(states, weights):
    total = float(sum(weights))
    out = copy.deepcopy(states[0])
    for key in out:
        if out[key].dtype.is_floating_point:
            acc = torch.zeros_like(out[key], dtype=torch.float64)
            for st, w in zip(states, weights):
                acc += st[key].double() * (w / total)
            out[key] = acc.to(out[key].dtype)
    return out


def evaluate(model, loader):
    model.eval()
    correct, preds = 0, []
    with torch.no_grad():
        for batch in loader:
            p = model(batch["img"]).argmax(1)
            preds.append(p)
            correct += (p == batch["label"]).sum().item()
    return correct / len(loader.dataset), len(torch.unique(torch.cat(preds)))


def run(name, build_fn, imagenet_norm, lr, wd=0.0, augment=False, batch_size=32):
    torch.manual_seed(42)
    clients, val = load_shards(imagenet_norm, augment)
    global_model = build_fn()
    vl = DataLoader(val, batch_size=32)

    print(f"\n=== {name} ===")
    print(f"    lr={lr} wd={wd} augment={augment} local_epochs={LOCAL_EPOCHS}")

    best_acc, best_round = 0.0, 0
    for r in range(1, ROUNDS + 1):
        states, weights, losses = [], [], []
        for ds in clients:
            m = copy.deepcopy(global_model)
            losses.append(local_train(m, ds, LOCAL_EPOCHS, lr, batch_size, wd))
            states.append(m.state_dict())
            weights.append(len(ds))
        global_model.load_state_dict(fedavg(states, weights))
        acc, nuniq = evaluate(global_model, vl)
        if acc > best_acc:
            best_acc, best_round = acc, r
        flag = "  <-- en iyi" if r == best_round else ""
        print(f"  round {r:2d}: train_loss={np.mean(losses):.4f}  "
              f"val_acc={acc:.4f}  ({nuniq}/11){flag}")
    print(f"  >>> EN IYI: round {best_round}, val_acc={best_acc:.4f}")


def main():
    if not os.path.isdir(SHARD_DIR):
        sys.exit(f"Shard klasoru yok: {SHARD_DIR}")

    # En umut verici aday, platoyu bulmak icin 15 round
    run("C) SqueezeNet on-egitimli, lr=0.005", lambda: make_squeezenet(True),
        True, lr=0.005)

    # Ayni ama sifirdan -> on-egitimin net katkisi (dogru lr'de)
    run("D) SqueezeNet sifirdan, lr=0.005", lambda: make_squeezenet(False),
        True, lr=0.005)

    # On-egitimli + weight decay (asiri ogrenmeyi geciktirir)
    run("E) SqueezeNet on-egitimli, lr=0.005, wd=1e-4",
        lambda: make_squeezenet(True), True, lr=0.005, wd=1e-4)

    # On-egitimli + augmentasyon (asiri ogrenmeye karsi)
    run("F) SqueezeNet on-egitimli, lr=0.005, augment",
        lambda: make_squeezenet(True), True, lr=0.005, augment=True)


if __name__ == "__main__":
    main()