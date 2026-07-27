"""Yerel FedAvg simulatoru — LAPTOPTA calistirilir, Flower KULLANMAZ.

SqueezeNet 1.1'i (onceden egitilmis ve sifirdan) mevcut modelle karsilastirir.
Pi'lerdeki ~35 dakikalik kosulari beklemeden ogrenme davranisini gosterir.

Onceden egitilmis agirliklar SADECE burada indirilir (laptopta internet var).
Gercek kosuda ServerApp bunlari baslangic modeli olarak kullanacak, Pi'ler
FL protokoluyle alacak — cihazlar hicbir sey indirmez.

Kullanim:
    python fedavg_sim_squeeze.py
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
ROUNDS = 6
LOCAL_EPOCHS = 2

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class ShardDataset(Dataset):
    def __init__(self, images, labels, imagenet_norm=False):
        self.images, self.labels = images, labels
        self.imagenet_norm = imagenet_norm

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).contiguous().float()
        img = img.div_(255.0)
        if self.imagenet_norm:
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
        else:
            img = img.sub_(0.5).div_(0.5)
        return {"img": img, "label": int(self.labels[idx])}


class CustomNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16)
        self.c2, self.n2 = nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32)
        self.c3, self.n3 = nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.c4, self.n4 = nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.n1(self.c1(x))))
        x = self.pool(F.relu(self.n2(self.c2(x))))
        x = self.pool(F.relu(self.n3(self.c3(x))))
        x = self.pool(F.relu(self.n4(self.c4(x))))
        return self.fc2(F.relu(self.fc1(torch.flatten(self.gap(x), 1))))


def make_squeezenet(pretrained: bool, num_classes=NUM_CLASSES):
    from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1
    w = SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
    m = squeezenet1_1(weights=w)
    m.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
    m.num_classes = num_classes
    return m


def load_shards(imagenet_norm):
    clients, val_i, val_l = [], [], []
    for pid in range(NUM_CLIENTS):
        path = os.path.join(SHARD_DIR, f"shard_{pid}.npz")
        with np.load(path) as d:
            clients.append(ShardDataset(d["train_images"], d["train_labels"],
                                        imagenet_norm))
            val_i.append(d["val_images"])
            val_l.append(d["val_labels"])
    val = ShardDataset(np.concatenate(val_i), np.concatenate(val_l), imagenet_norm)
    return clients, val


def local_train(model, dataset, epochs, lr, batch_size):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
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


def run(name, build_fn, imagenet_norm, lr, batch_size=32):
    torch.manual_seed(42)
    clients, val = load_shards(imagenet_norm)
    global_model = build_fn()
    n_state = sum(v.numel() for v in global_model.state_dict().values())
    vl = DataLoader(val, batch_size=32)

    print(f"\n=== {name} ===")
    print(f"    lr={lr} local_epochs={LOCAL_EPOCHS} batch={batch_size} "
          f"| FL transfer {n_state * 4 / 1024 / 1024:.2f} MB")

    acc, nuniq = evaluate(global_model, vl)
    print(f"  round  0: (baslangic)          val_acc={acc:.4f}  "
          f"farkli_tahmin={nuniq}/11")

    for r in range(1, ROUNDS + 1):
        states, weights, losses = [], [], []
        for ds in clients:
            m = copy.deepcopy(global_model)
            losses.append(local_train(m, ds, LOCAL_EPOCHS, lr, batch_size))
            states.append(m.state_dict())
            weights.append(len(ds))
        global_model.load_state_dict(fedavg(states, weights))
        acc, nuniq = evaluate(global_model, vl)
        print(f"  round {r:2d}: train_loss={np.mean(losses):.4f}  "
              f"val_acc={acc:.4f}  farkli_tahmin={nuniq}/11")


def main():
    if not os.path.isdir(SHARD_DIR):
        sys.exit(f"Shard klasoru yok: {SHARD_DIR}")

    # Referans: mevcut model (Pi'lerde 0.6022 verdi)
    run("A) Mevcut CustomNet", CustomNet, False, lr=0.01)

    # SqueezeNet sifirdan — onceden egitilmis agirligin katkisini izole eder
    run("B) SqueezeNet sifirdan", lambda: make_squeezenet(False), True, lr=0.01)

    # SqueezeNet onceden egitilmis — asil aday
    run("C) SqueezeNet onceden egitilmis", lambda: make_squeezenet(True), True,
        lr=0.01)

    # BatchNorm yok, dusuk lr daha kararli olabilir
    run("D) SqueezeNet onceden egitilmis, lr=0.005",
        lambda: make_squeezenet(True), True, lr=0.005)


if __name__ == "__main__":
    main()