"""Pi Zero profil olcumu — CIHAZDA calistirilir, Flower KULLANMAZ.

Bir round'da zamanin nereye gittigini asama asama olcer.

Kullanim (pizero'da, venv aktifken):
    cd ~/flower_projesi && source venv/bin/activate
    python3 profile_pizero.py

Thread sayisini denemek icin:
    OMP_NUM_THREADS=1 python3 profile_pizero.py
    OMP_NUM_THREADS=2 python3 profile_pizero.py
"""

import os
import resource
import time

t0 = time.time()

import numpy as np  # noqa: E402

t_numpy = time.time()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

t_torch = time.time()

SHARD = "/home/fladmin/flower_projesi/data/shard_4.npz"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
EPOCHS = 2
NUM_CLASSES = 11


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def stamp(label, t_start):
    print(f"{label:32s} {time.time() - t_start:7.2f}s   tepe_RSS={rss_mb():6.1f} MB")


print(f"\nthreads={torch.get_num_threads()}  "
      f"interop={torch.get_num_interop_threads()}  batch={BATCH_SIZE}")
print("-" * 62)
stamp("numpy import", t0)
stamp("torch import", t_numpy)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16)
        self.c2, self.n2 = nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32)
        self.c3, self.n3 = nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.c4, self.n4 = nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):
        x = self.pool(F.relu(self.n1(self.c1(x))))
        x = self.pool(F.relu(self.n2(self.c2(x))))
        x = self.pool(F.relu(self.n3(self.c3(x))))
        x = self.pool(F.relu(self.n4(self.c4(x))))
        return self.fc2(F.relu(self.fc1(torch.flatten(self.gap(x), 1))))



class ShardDataset(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).contiguous().float()
        img = img.div_(255.0).sub_(0.5).div_(0.5)
        return {"img": img, "label": int(self.labels[idx])}


t = time.time()
with np.load(SHARD) as d:
    ds = ShardDataset(d["train_images"], d["train_labels"])
stamp(f"shard yukleme ({len(ds)} goruntu)", t)

t = time.time()
model = Net()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
crit = nn.CrossEntropyLoss()
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
stamp("model + optimizer kurulumu", t)

n_batches = len(loader)
print(f"\nepoch basina {n_batches} batch")

for ep in range(EPOCHS):
    t = time.time()
    model.train()
    first_batch_t = None
    for i, batch in enumerate(loader):
        bt = time.time()
        opt.zero_grad()
        loss = crit(model(batch["img"]), batch["label"])
        loss.backward()
        opt.step()
        if i == 0:
            first_batch_t = time.time() - bt
    dt = time.time() - t
    print(f"epoch {ep+1}: {dt:6.2f}s  ({dt/n_batches:.2f}s/batch, "
          f"ilk batch {first_batch_t:.2f}s)  tepe_RSS={rss_mb():.1f} MB")

print("-" * 62)
print(f"TOPLAM (import dahil): {time.time() - t0:.2f}s")
print(f"Tepe RSS: {rss_mb():.1f} MB")