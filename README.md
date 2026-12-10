# Federated Learning on a Heterogeneous Raspberry Pi Cluster

Training an image classifier **across five real Raspberry Pi devices** with [Flower](https://flower.ai) and PyTorch, where no device ever shares its raw data. The task is **fish disease classification** (11 classes, including healthy fish), and the cluster deliberately mixes strong and very weak hardware:

| Node | Hardware | Relative compute weight |
|---|---|---|
| `pi5-head`, `pi5-worker1`, `pi5-worker2` | Raspberry Pi 5 (4× Cortex-A76 @ 2.4 GHz) | 1.00 |
| `pi3-worker1` | Raspberry Pi 3 (4× Cortex-A53 @ 1.2 GHz, 1 GB) | 0.40 |
| `pizero-worker1` | Raspberry Pi Zero 2 W (4× Cortex-A53 @ 1.0 GHz, **512 MB**) | 0.20 |

A laptop runs the Flower **ServerApp** (FedAvg + central evaluation on a held-out test set); each Pi runs a **ClientApp** that trains locally on its own shard and sends back only model weights.

---

## 🔍 What makes it interesting

**1. Capacity-weighted data sharding.** Shards are sized in proportion to each device's compute weight, so the Pi Zero gets ~5× less data than a Pi 5. This balances round time across devices and prevents the Pi Zero from swap-thrashing. FedAvg already weights updates by `num-examples`, so unequal shards stay mathematically correct.

**2. Leakage-free splits.** The source dataset (Roboflow export) contains several augmented copies of each original image. Splitting by **source image** instead of by file keeps all variants of an image in the same split, so validation and test accuracy aren't inflated.

**3. Model choice driven by on-device profiling.** `profile_models.py` and `profile_pizero.py` run *on the Pi Zero* and measure import time, peak RSS and per-batch latency stage by stage. Based on this, the model is **SqueezeNet 1.1** (ImageNet-pretrained weights are loaded on the server only and reach the Pis through the FL protocol, so the devices never need internet access).

**4. Fast iteration with a local FedAvg simulator.** Real runs on the cluster take ~38 minutes, so `fedavg_sim*.py` reproduces FedAvg with 5 virtual clients on a laptop to tune learning rate, pretraining, weight decay and augmentation before deploying. Findings: lr = 0.005 works far better than 0.01 for SqueezeNet, and 6 rounds are not enough to reach the plateau.

<!-- TODO: results (accuracy per round, best accuracy, round time per device) -->

---

## 🗂️ Repository

| File | Runs on | Purpose |
|---|---|---|
| `pytorchexample/server_app.py` | Laptop | Flower ServerApp: FedAvg, central evaluation, saves final model |
| `pytorchexample/client_app.py` | Each Pi | Flower ClientApp: local training / evaluation on the device's shard |
| `pytorchexample/task.py` | Both | SqueezeNet 1.1 model, shard dataset, train / test loops |
| `pytorchexample/make_fishlens_shards.py` | Laptop | Converts the detection dataset to classification and builds weighted `.npz` shards |
| `fedavg_sim.py`, `fedavg_sim_squeeze*.py` | Laptop | Local FedAvg simulation and hyperparameter experiments |
| `profile_models.py`, `profile_pizero.py` | Pi Zero | Memory and latency profiling |
| `sanity.py` | Laptop | Centralized sanity check (does the model learn at all?) |
| `pytorchexample/check_source_overlap.py` | Laptop | Verifies that train / valid / test share no source images |
| `pytorchexample/task_cifar.py`, `make_shards.py` | Both | Earlier CIFAR-10 baseline used to validate the pipeline |

## ⚙️ Running

```bash
pip install -e .                                   # flwr, torch, torchvision
python pytorchexample/make_fishlens_shards.py      # build shards, copy shard_<id>.npz to each Pi
flwr run . <federation>                            # start the run from the laptop
```

Run configuration (`pyproject.toml`): 20 rounds, 2 local epochs, lr 0.005, batch size 32.

---

Built on top of Flower's [PyTorch quickstart](https://github.com/adap/flower/tree/main/examples/quickstart-pytorch) (Apache-2.0).
