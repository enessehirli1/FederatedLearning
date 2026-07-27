"""Pi Zero model karsilastirma profili — CIHAZDA calistirilir, Flower KULLANMAZ.

Mevcut ozel CNN ile SqueezeNet 1.1'i ayni kosullarda olcer:
import suresi, tepe RSS, batch basina sure.

ONEMLI: SqueezeNet weights=None ile kurulur (internet gerekmez). Onceden
egitilmis agirliklar gercek kosuda laptoptan FL protokoluyle gelecek.

Kullanim (pizero'da, venv aktifken):
    python3 profile_models.py                    # ikisini de, batch 8
    MODEL=squeeze BATCH_SIZE=4 python3 profile_models.py
    MODEL=custom  BATCH_SIZE=8 python3 profile_models.py
"""

import os
import resource
import time

t0 = time.time()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

t_import = time.time()

SHARD = "/home/fladmin/flower_projesi/data/shard_4.npz"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
WHICH = os.environ.get("MODEL", "both")
EPOCHS = 1
NUM_CLASSES = 11

# ImageNet normalizasyonu (onceden egitilmis agirliklar bunu bekler)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class CustomNet(nn.Module):
    """Mevcut model — 4 conv blogu + BatchNorm, ~193K parametre."""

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


def make_squeezenet(num_classes=NUM_CLASSES):
    """SqueezeNet 1.1, rastgele agirliklarla (indirme yok)."""
    from torchvision.models import squeezenet1_1
    m = squeezenet1_1(weights=None, num_classes=1000)
    # 1000 sinifli son katmani 11 sinifla degistir
    m.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
    m.num_classes = num_classes
    return m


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


def run(name, build_fn, imagenet_norm):
    print(f"\n{'=' * 62}")
    print(f"{name}   batch={BATCH_SIZE}  threads={torch.get_num_threads()}")
    print("=" * 62)

    t = time.time()
    with np.load(SHARD) as d:
        ds = ShardDataset(d["train_images"], d["train_labels"], imagenet_norm)
        shape = d["train_images"].shape
    print(f"shard yukleme          {time.time() - t:6.2f}s   {shape}")

    t = time.time()
    model = build_fn()
    n_par = sum(p.numel() for p in model.parameters())
    n_state = sum(v.numel() for v in model.state_dict().values())
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    print(f"model kurulumu         {time.time() - t:6.2f}s   "
          f"tepe_RSS={rss_mb():.1f} MB")
    print(f"parametre: {n_par:,}   FL transfer: {n_state * 4 / 1024 / 1024:.2f} MB")

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    n_batches = len(loader)

    for ep in range(EPOCHS):
        t = time.time()
        model.train()
        first = None
        for i, batch in enumerate(loader):
            bt = time.time()
            opt.zero_grad()
            loss = crit(model(batch["img"]), batch["label"])
            loss.backward()
            opt.step()
            if i == 0:
                first = time.time() - bt
        dt = time.time() - t
        print(f"epoch {ep + 1}: {dt:7.2f}s  ({n_batches} batch, "
              f"{dt / n_batches:.2f}s/batch, ilk {first:.2f}s)")

    print(f"TEPE RSS: {rss_mb():.1f} MB")
    return rss_mb()


print(f"import suresi: {t_import - t0:.2f}s   tepe_RSS={rss_mb():.1f} MB")

if WHICH in ("custom", "both"):
    run("MEVCUT MODEL (CustomNet)", CustomNet, imagenet_norm=False)

if WHICH in ("squeeze", "both"):
    run("SQUEEZENET 1.1", make_squeezenet, imagenet_norm=True)

print(f"\n{'=' * 62}")
print(f"Sureç tepe RSS (toplam): {rss_mb():.1f} MB")
print("Kullanilabilir bellegi gormek icin ayri terminalde: free -h")