"""pytorchexample: A Flower / PyTorch app."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.transforms import Compose, Normalize, ToTensor

# On-dilimlenmis .npz dosyalarinin bulundugu klasor.
# SHARD_DIR ortam degiskeni ile ezilebilir (or. laptopta test icin).
SHARD_DIR = os.environ.get("SHARD_DIR", "/home/fladmin/flower_projesi/data")


class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


class ShardDataset(Dataset):
    """Bellekte uint8 tutar, donusumu ornek bazinda uygular.
    Her ornegi {"img", "label"} sozlugu olarak dondurur; boylece train()/test()
    icindeki batch["img"] / batch["label"] kullanimi degismeden calisir."""

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images  # (N, 32, 32, 3) uint8
        self.labels = labels  # (N,) int64

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = pytorch_transforms(self.images[idx])
        label = int(self.labels[idx])
        return {"img": img, "label": label}


def _load_npz(filename: str) -> ShardDataset:
    path = os.path.join(SHARD_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Veri dosyasi bulunamadi: {path}\n"
            f"Bu cihaza dogru shard kopyalandi mi? (SHARD_DIR={SHARD_DIR})"
        )
    with np.load(path) as data:
        images = data["images"]
        labels = data["labels"]
    return ShardDataset(images, labels)


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Bu cihaza ait on-dilimlenmis shard'i yukler (tam veri setini ACMAZ).
    shard_{partition_id}.npz dosyasi cihazda bulunmalidir."""
    partition = _load_npz(f"shard_{partition_id}.npz")

    # Shard icinde %80 train / %20 yerel-test (deterministik).
    n_test = int(len(partition) * 0.2)
    n_train = len(partition) - n_test
    generator = torch.Generator().manual_seed(42)
    train_subset, test_subset = random_split(
        partition, [n_train, n_test], generator=generator
    )

    trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_subset, batch_size=batch_size)
    return trainloader, testloader


def load_centralized_dataset():
    """Sunucu tarafi (centralized) degerlendirme icin tam test setini yukler.
    Sadece ServerApp'in calistigi cihazda (pi5-head) test_full.npz gereklidir."""
    test_dataset = _load_npz("test_full.npz")
    return DataLoader(test_dataset, batch_size=128)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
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