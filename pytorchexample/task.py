"""pytorchexample: A Flower / PyTorch app — fishlens (11 sinif, 128x128)."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import squeezenet1_1

# On-dilimlenmis .npz dosyalarinin bulundugu klasor.
# Laptopta (ServerApp) calistirmadan once:  set SHARD_DIR=...\fishlens_shards
SHARD_DIR = os.environ.get("SHARD_DIR", "/home/fladmin/flower_projesi/data")

NUM_CLASSES = 11
IMG_SIZE = 128


NUM_CLASSES = 11


def Net(pretrained: bool = False):
    """SqueezeNet 1.1, 11 sinifa uyarlanmis.
    pretrained=True sadece sunucuda (laptop) kullanilir; Pi'ler weights=None
    ile mimariyi kurup FL protokoluyle gelen agirliklari yukler."""
    from torchvision.models import SqueezeNet1_1_Weights
    weights = SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
    model = squeezenet1_1(weights=weights)
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.num_classes = NUM_CLASSES
    return model



class ShardDataset(Dataset):
    """Bellekte uint8 tutar, donusumu ornek bazinda uygular.
    Her ornegi {"img", "label"} sozlugu olarak dondurur; boylece train()/test()
    icindeki batch["img"] / batch["label"] kullanimi degismeden calisir."""

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images  # (N, 128, 128, 3) uint8
        self.labels = labels  # (N,) int64

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).contiguous().float()
        img = img.div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = (img - mean) / std
        return {"img": img, "label": int(self.labels[idx])}


def _npz_path(filename: str) -> str:
    path = os.path.join(SHARD_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Veri dosyasi bulunamadi: {path}\n"
            f"Bu cihaza dogru shard kopyalandi mi? (SHARD_DIR={SHARD_DIR})"
        )
    return path


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Bu cihaza ait shard'i yukler. shard_{partition_id}.npz icinde hem
    egitim hem dogrulama verisi bulunur (kaynak-bazli bolunmus, sizinti yok)."""
    batch_size = int(os.environ.get("BATCH_SIZE_OVERRIDE", batch_size))
    with np.load(_npz_path(f"shard_{partition_id}.npz")) as d:
        train_ds = ShardDataset(d["train_images"], d["train_labels"])
        val_ds = ShardDataset(d["val_images"], d["val_labels"])

    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(val_ds, batch_size=batch_size)
    return trainloader, valloader


def load_centralized_dataset():
    """Sunucu tarafi degerlendirme icin tam test setini yukler.
    Sadece ServerApp'in calistigi makinede test_full.npz gereklidir."""
    with np.load(_npz_path("test_full.npz")) as d:
        dataset = ShardDataset(d["images"], d["labels"])
    return DataLoader(dataset, batch_size=64)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy