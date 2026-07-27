"""pytorchexample: A Flower / PyTorch app — fishlens (11 sinif, 128x128)."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# On-dilimlenmis .npz dosyalarinin bulundugu klasor.
# Laptopta (ServerApp) calistirmadan once:  set SHARD_DIR=...\fishlens_shards
SHARD_DIR = os.environ.get("SHARD_DIR", "/home/fladmin/flower_projesi/data")

NUM_CLASSES = 11
IMG_SIZE = 128


class Net(nn.Module):
    """64x64 veya 128x128 girdi icin kucuk CNN (11 sinif), BatchNorm'lu."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)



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
        img = img.div_(255.0).sub_(0.5).div_(0.5)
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
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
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