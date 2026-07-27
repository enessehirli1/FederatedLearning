"""Yerel FedAvg simulatoru — LAPTOPTA calistirilir, Flower KULLANMAZ.

Amac: Pi'lerdeki 38 dakikalik kosulari beklemeden FL davranisini cogaltmak.
5 sanal istemci, her round sonunda agirlik ortalamasi (FedAvg).

Kullanim:
    python fedavg_sim.py
"""

import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pytorchexample.task import ShardDataset  # noqa: E402

SHARD_DIR = r"C:\Users\eness\Desktop\flower\staj\fishlens_shards_64"
NUM_CLIENTS = 5
NUM_CLASSES = 11


def make_net(norm: str):
    """norm: 'batch' | 'group' | 'none'"""

    def nrm(ch):
        if norm == "batch":
            return nn.BatchNorm2d(ch)
        if norm == "group":
            return nn.GroupNorm(min(8, ch), ch)
        return nn.Identity()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1), nrm(16)
            self.c2, self.n2 = nn.Conv2d(16, 32, 3, padding=1), nrm(32)
            self.c3, self.n3 = nn.Conv2d(32, 64, 3, padding=1), nrm(64)
            self.c4, self.n4 = nn.Conv2d(64, 64, 3, padding=1), nrm(64)
            self.pool = nn.MaxPool2d(2, 2)
            self.gap = nn.AdaptiveAvgPool2d((4, 4))
            self.fc1 = nn.Linear(64 * 4 * 4, 128)
            self.fc2 = nn.Linear(128, NUM_CLASSES)

        def forward(self, x):
            x = self.pool(F.relu(self.n1(self.c1(x))))
            x = self.pool(F.relu(self.n2(self.c2(x))))
            x = self.pool(F.relu(self.n3(self.c3(x))))
            x = self.pool(F.relu(self.n4(self.c4(x))))
            x = torch.flatten(self.gap(x), 1)
            return self.fc2(F.relu(self.fc1(x)))

    return Net()


def load_shards():
    clients, val_i, val_l = [], [], []
    for pid in range(NUM_CLIENTS):
        with np.load(os.path.join(SHARD_DIR, f"shard_{pid}.npz")) as d:
            clients.append(ShardDataset(d["train_images"], d["train_labels"]))
            val_i.append(d["val_images"])
            val_l.append(d["val_labels"])
    val = ShardDataset(np.concatenate(val_i), np.concatenate(val_l))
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
        # tamsayi tensorleri (num_batches_tracked) ilk istemciden alinir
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


def run(name, norm, rounds, local_epochs, lr, batch_size, clients, val):
    torch.manual_seed(42)
    global_model = make_net(norm)
    vl = DataLoader(val, batch_size=64)

    print(f"\n=== {name} ===")
    print(f"    norm={norm} rounds={rounds} local_epochs={local_epochs} "
          f"lr={lr} batch={batch_size}")
    for r in range(1, rounds + 1):
        states, weights, losses = [], [], []
        for ds in clients:
            m = copy.deepcopy(global_model)
            losses.append(local_train(m, ds, local_epochs, lr, batch_size))
            states.append(m.state_dict())
            weights.append(len(ds))
        global_model.load_state_dict(fedavg(states, weights))
        acc, nuniq = evaluate(global_model, vl)
        print(f"  round {r:2d}: train_loss={np.mean(losses):.4f}  "
              f"val_acc={acc:.4f}  farkli_tahmin={nuniq}/11")


def main():
    clients, val = load_shards()
    print(f"istemci basina train: {[len(c) for c in clients]}  val: {len(val)}")

    # Sadece lr degisti (A'ya gore)
    run("D) lr=0.01, local_epochs=1, batch=16", "batch", 6, 1, 0.01, 16,
        clients, val)

    # lr + batch degisti
    run("E) lr=0.01, local_epochs=1, batch=32", "batch", 6, 1, 0.01, 32,
        clients, val)

    # ara nokta: 2 epoch
    run("F) lr=0.01, local_epochs=2, batch=32", "batch", 6, 2, 0.01, 32,
        clients, val)


if __name__ == "__main__":
    main()