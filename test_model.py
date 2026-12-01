"""
Quick, CPU-only sanity check of the model construction.

    python3 test_model.py

Builds AlexNet (ImageNet variant) with divisive normalization (`get_HCdivmodel`)
and without it (`get_baselinemodel`), and runs a forward / backward pass on random
input. The two helpers can also be imported to obtain untrained models.
"""
import copy

import torch

from modules.network.get_model import get_model

model_config = {'type': 'alexnet',
 'mean_std': 0.01,
 'std': 0.01,
 'std_ratio': 0.01,
 'batchnorm': True,
 'activation': 'half-square',
 'weight_init': 'kaiming',
 'nonlinearity': 'relu',
 'l1reg': 0,
 'relu': True,
 'for_dataset': 'imagenet',
 'num_classes': 1000,
 'divnorm_specs': {'type': 'nonorm',
  'fix_all': False,
  'single_gamma': False,
  'single_sigma': False,
  'fix_gamma': False,
  'fix_sigma': False,
  'normalize_gamma': False,
  'normalize_sigma': False,
  'eps': 0,
  'sigma': 1.0,
  'gamma': 1.0,
  'lamb': 10.0,
  'alpha': 0.1,
  'beta': 1.0,
  'k': 10.0,
  'p': 0.5,
  'power': 2}}


def get_HCdivmodel():
    config = copy.deepcopy(model_config)
    config['divnorm_specs']['type'] = 'ours'
    return get_model(config)


def get_baselinemodel():
    config = copy.deepcopy(model_config)
    config['divnorm_specs']['type'] = 'nonorm'
    return get_model(config)


if __name__ == '__main__':
    x = torch.randn(2, 3, 224, 224)
    for name, build in [('divnorm', get_HCdivmodel), ('baseline', get_baselinemodel)]:
        model = build()
        out = model(x)
        assert out.shape == (2, model_config['num_classes']), out.shape
        assert torch.isfinite(out).all(), f"{name}: non-finite output"
        out.sum().backward()
        print(f"{name}: OK, output shape {tuple(out.shape)}")
