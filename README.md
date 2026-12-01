# Divisive_Normalization

## Table of Contents
[Using the divisive normalization layer](#using-the-divisive-normalization-layer)  
[Environment](#environment)  
[Data](#data)  
[How to train](#how-to-train)  
[How to evaluate](#how-to-evaluate)  
[Preferred hardware settings](#hardware-settings)  
[Directory and file structure](#directory-and-file-structure)  

## Using the divisive normalization layer
`structures/get_divnorm.py` returns a divisive normalization module for a layer with `out_channels` channels:

```python
import torch
from structures.get_divnorm import get_divnorm

args_divnorm = {
    "type": "ours",        # "ours" (Heeger-style, ours) or "ken" (Miller-style, exponential kernel)
    "p": 0.5,              # pool size = 2 ** int(p * log2(out_channels)); p = 1 -> a single pool over all channels
    "power": 2,
    "gamma": 1.0, "sigma": 1.0, "eps": 0,
    "fix_all": False, "fix_gamma": False, "fix_sigma": False,
    "single_gamma": False, "single_sigma": False,
    "normalize_gamma": False, "normalize_sigma": False,
    "lamb": 10.0, "alpha": 0.1, "beta": 1.0, "k": 10.0,   # only used by "ken"
}
dn = get_divnorm(64, args_divnorm)
y = dn(torch.randn(8, 64, 32, 32))   # same shape as the input
```

- `divisive_normalization_heeger.py`: our layer with multiple pools of channels and learnable `gamma` / `sigma` per pool.
- `divisive_normalization_plain.py`: the special case with a single pool (`p = 1`).
- `divisive_normalization_miller.py`: divisive normalization with an exponential kernel across channels (baseline).

## Environment
Use the Dockerfile in this repo (PyTorch 2.0, CUDA 11.7):
```shell
$ docker build -t divnorm .
$ docker run --gpus all -it -v /path/to/datasets:/inputdata -v $(pwd):/workspace divnorm
```
Alternatively, install the dependencies with `pip install -r requirements.txt`.
NVIDIA DALI is only needed for the GPU ImageNet dataloader (`data-gpu=true`).

To sanity check the installation (CPU only, no data needed):
```shell
$ python3 test_model.py
```

## Data
The dataset root is set by `data-path` (default `/inputdata`).
- **CIFAR-100** is downloaded automatically by torchvision into `data-path`.
- **ImageNet** (ILSVRC-2012) must be obtained from [image-net.org](https://image-net.org) and arranged as
  ```
  <data-path>/imagenet_train/train/<class>/<images>
  <data-path>/imagenet_val_50k/val/<class>/<images>
  ```
  If the folders are missing but `<data-path>/imagenet.tar` / `<data-path>/imagenet_val_50k.tar` exist, they are extracted automatically.
  You can also set `data-imagenet_train_url` / `data-imagenet_val_url` to download those archives from your own storage.

## How to train
```shell
$ python3 experiments/train_model.py <exp name> <dataset> <model> <key-value pairs>
```
- `<dataset>`: `imagenet` or `cifar100`
- `<model>`: `alexnet`, `resnet18`, `resnet50`, `vgg16` (CIFAR-100 supports `alexnet` only)
- A CUDA GPU is required.

Hyperparameters are read from the corresponding json file in `configs/` and can be overridden on the command line
with `key1-key2=value` pairs (nested keys separated by `-`, no spaces around `=`), e.g. `data-bz=128 optimizer-lr=0.01`.

Results (config, per-epoch loss / accuracy, conv1 weights and the best checkpoint) are written to `run/<exp name>/`.

### Examples
- AlexNet on CIFAR-100
  ```shell
  $ python3 experiments/train_model.py alexnet_cifar100 cifar100 alexnet
  ```
- AlexNet on ImageNet
  ```shell
  $ python3 experiments/train_model.py alexnet_imagenet imagenet alexnet data-path=/path/to/datasets
  ```

### Controlling model structure
A few hyperparameters in the config modify the model structure:
1. The existence of **relu**: `model-relu`
2. The existence of **batchnorm**: `model-batchnorm`
3. The existence of **divnorm**: `model-divnorm_specs-type` (`ours` means our divnorm, `ken` the exponential-kernel baseline, `nonorm` means no divnorm)
   For divnorm in **resnet**, to use divnorm as the activation function, set `model-divnorm_specs-asact=true`.

After each conv layer, the order is conv → relu → divnorm → batchnorm (each optional).

```shell
$ python3 experiments/train_model.py alexnet_dn_norelu imagenet alexnet model-relu=false model-divnorm_specs-type=ours
```
This trains AlexNet on ImageNet with no relu and divisive normalization as the activation function.

## How to evaluate
`experiments/test_model.py` evaluates a trained checkpoint on every dataset (torchvision `ImageFolder`) found under `data-path`
and writes loss / top-1 / top-5 accuracy to a CSV. Settings are in `configs/config_test.json`; the `model` section must match the
config the checkpoint was trained with.
```shell
$ python3 experiments/test_model.py model-load_path=run/<exp name>/<exp name>_best_model.pth data-path=/path/to/test_datasets
```

## Hardware settings
**For ImageNet**
- ~ 300 G ephemeral storage
- 1 NVIDIA GPU
### CPU Dataloaders
- 12 CPU / 10 num_workers
- 40 G Memory
#### CIFAR100
- 8 CPU / 8 num_workers
- request 6 G / limit 18 G memory
### GPU Dataloaders (preferred & faster for small model)
- 8 CPU / 8 num_workers
- request 12 G / limit 18 G memory

## Directory and file structure
- `configs`: hyperparameters for each experiment
- `experiments`: executable scripts for training (`train_model.py`) and evaluation (`test_model.py`)
- `modules`: data loading, models, training / testing loops, and the experiment recorder
- `structures`: this project's core contribution: implementations of divisive normalization
- `test_model.py`: quick CPU sanity check of model construction
