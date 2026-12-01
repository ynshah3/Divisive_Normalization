"""
Train a model.

******************How to run******************

python3 experiments/train_model.py <exp name> <dataset> <model> *<key1-key2=value pairs>

    <dataset>: imagenet | cifar100
    <model>:   alexnet | resnet18 | resnet50 | vgg16   (cifar100 supports alexnet only)

*************Common Key Value Pairs Example**************

data-path=/path/to/datasets
data-bz=128
training-epochs=10
optimizer-name=adam
optimizer-lr=0.01
model-divnorm_specs-type=ours    (ours / ken / nonorm)
model-divnorm_specs-p=1
lr_scheduler-patience=5

******************Call Example******************

python3 experiments/train_model.py alexnet_c100_dn cifar100 alexnet model-divnorm_specs-type=ours
python3 experiments/train_model.py alexnet_in_dn imagenet alexnet model-relu=false model-divnorm_specs-type=ours
python3 experiments/train_model.py resnet50_in_dn imagenet resnet50 model-divnorm_specs-type=ours model-divnorm_specs-asact=true

"""
import sys
import os
# append the repository root to the path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT)
import multiprocessing

import torch

from modules.utils.read_config import read_config_in_dir, change_config
from modules.data.get_dataloaders import get_dataloaders
from modules.network.get_model import get_model
from modules.train.get_trainer import get_trainer, prepare_trainer
from modules.recorder.get_recorder import get_recorder
from modules.seed.set_seed import set_overall_seed

from modules.utils.send_emails import send_emails, format_result

CONFIG_DIR = os.path.join(ROOT, 'configs')
CONFIGS = {
    ('imagenet', 'alexnet'): 'config_alexnet_imagenet.json',
    ('imagenet', 'resnet18'): 'config_resnet18_imagenet.json',
    ('imagenet', 'resnet50'): 'config_resnet50_imagenet.json',
    ('imagenet', 'vgg16'): 'config_vgg16_imagenet.json',
    ('cifar100', 'alexnet'): 'config_alexnet_cifar100.json',
}

if __name__ == '__main__':

    # SET UP
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)

    exp_name = sys.argv[1]
    dataset = sys.argv[2]
    model_name = sys.argv[3]
    args = sys.argv[4:]

    if (dataset, model_name) not in CONFIGS:
        supported = ', '.join(f'{d}/{m}' for d, m in CONFIGS)
        raise ValueError(f"Unsupported dataset/model '{dataset}/{model_name}'. Supported: {supported}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not detected on this machine")

    if dataset == 'imagenet':
        multiprocessing.set_start_method("forkserver")

    # Read the config
    config_dict = read_config_in_dir(CONFIG_DIR, CONFIGS[(dataset, model_name)])
    config_dict['exp_name'] = exp_name
    config_dict = change_config(args, config_dict)

    print(config_dict)

    # EXPERIMENTS

    seed = config_dict['seed']
    set_overall_seed(seed)

    loaders = get_dataloaders(config_dict['data'])
    model = get_model(config_dict['model'])
    recorder = get_recorder(config_dict, model)

    args_train, model, optimizer, lr_scheduler, criterion, loaders \
        = prepare_trainer(config_dict, model, loaders)

    trainer = get_trainer(args_train, model, optimizer, lr_scheduler, criterion, loaders, recorder)

    best_val_acc, runtime = trainer.train()

    # RESULTS

    print(f"best_val_acc: {best_val_acc}")
    print(f"run time: {runtime}")

    if config_dict['email_result']:
        # send the email
        train_loss, train_acc, val_loss, val_acc = trainer.get_stats()
        email_context = format_result(train_loss, train_acc, val_loss, val_acc, runtime)

        subject = "exp " + config_dict['exp_name'] + " result"
        recipients = config_dict['email_recipents']
        send_emails(subject, email_context, recipients)
