"""
Experiment recorder.

Records, under run/<exp_name>/:
- <exp_name>.txt: the experiment config
- <exp_name>.json: config, device, per-epoch train / val loss and accuracy, best results, run time
- <exp_name>_best_model.pth: state_dict of the model with the best validation accuracy
  (saved as {'model': state_dict}; only if recorder.model_saving_flag is true)
- <exp_name>_conv1_weights.txt: conv1 weights of the initial, best and final model
"""

LOG_PATH = './run'


import numpy as np
import os
import json

import torch
from copy import deepcopy

class experiment_recorder():
    def __init__(self, configs, model) -> None:
        """
        configs: experiment configuration dictionary
        model: the model to be trained (must implement get_layers())
        """

        self.model = model
        self.dataset_name = configs['data']['dataset']
        self.exp_name = configs['exp_name']
        self.model_saving_flag = configs['recorder']['model_saving_flag']

        # paths
        self.record_folder_path = os.path.join(LOG_PATH, configs['exp_name'])
        check_path(self.record_folder_path)
        self.record_file_path = os.path.join(self.record_folder_path, f"{configs['exp_name']}.txt")
        self.record_json_path = os.path.join(self.record_folder_path, f"{configs['exp_name']}.json")
        self.record_model_path = os.path.join(self.record_folder_path, f"{configs['exp_name']}_best_model.pth")

        # recorded statistics
        self.current_epoch = 0
        self.destination_epoch = configs['training']['epochs']
        self.status_dict = {'configs': configs,
                            'device': get_cuda_device_name(),
                            'best_acc': 0, 'best_loss': 100000, 'end_epoch': self.current_epoch,
                            'train_acc': [], 'train_loss': [],
                            'val_acc': [], 'val_loss': []
                            }

        # best model state dict (if saving flag on)
        self.best_model_dict_log = None
        if self.model_saving_flag:
            self.best_model_dict_log = deepcopy(model.state_dict())

        conv1_weight = model.get_layers()['conv1'].weight.data.detach().cpu().numpy()
        self.conv1_weights_dict = {'initial': conv1_weight,
                                   'best': conv1_weight,
                                   'final': None}

        log_to_file(self.record_file_path, '\n' + str(configs))
        write_to_json(self.record_json_path, self.status_dict)

        print(f'results will be stored in {self.record_folder_path}')

    def all_recorder_per_epoch(self, model, train_loss, train_acc, val_loss, val_acc):
        """Record the statistics of one epoch. Called at the end of every epoch."""
        self.status_dict['train_acc'].append(train_acc)
        self.status_dict['train_loss'].append(train_loss)
        self.status_dict['val_acc'].append(val_acc)
        self.status_dict['val_loss'].append(val_loss)

        self.current_epoch += 1

    def update_best_result(self, best_model, train_loss, train_acc, val_loss, val_acc):
        """Record the results and weights of a new best model."""
        self.status_dict['best_acc'] = val_acc
        self.status_dict['best_loss'] = val_loss
        self.status_dict['best_train_acc'] = train_acc
        self.status_dict['best_train_loss'] = train_loss
        self.conv1_weights_dict['best'] = best_model.get_layers()['conv1'].weight.data.detach().cpu().numpy()
        if self.model_saving_flag:
            self.best_model_dict_log = deepcopy(best_model.state_dict())

    def all_recorder_final(self, current_model):
        """Write all recorded results to disk. Called at the end of training."""
        self.model = current_model
        self.status_dict['end_epoch'] = self.current_epoch

        # results json (tensors converted to lists)
        def convert_tensor(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to('cpu').tolist()
            elif isinstance(obj, dict):
                return {k: convert_tensor(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_tensor(v) for v in obj]
            else:
                return obj
        serializable_data = convert_tensor(self.status_dict)

        write_to_json_in_dir(self.record_folder_path, f'{self.exp_name}.json', serializable_data)

        # best model
        if self.model_saving_flag:
            state_dict = {'model': self.best_model_dict_log}
            torch.save(state_dict, self.record_model_path)
            print(f'best model saved to {self.record_model_path}')

        # conv1 weights
        self.conv1_weights_dict['final'] = current_model.get_layers()['conv1'].weight.data.detach().cpu().numpy()
        for status, weights in self.conv1_weights_dict.items():
            self.log_weights(weights, model_status=status)

    def update_recorder_status_dict(self, key, value):
        """Set a first-level entry of the status dict."""
        self.status_dict[key] = value

    def append_recorder_status_dict(self, key, value):
        """Append value to the list stored at key (created if it does not exist)."""
        if key in self.status_dict:
            self.status_dict[key].append(value)
        else:
            self.status_dict[key] = [value]

    def log_weights(self, weights, model_status='initial'):
        """Append the flattened conv1 weights to <exp_name>_conv1_weights.txt under a header line."""
        weight_log_path = os.path.join(self.record_folder_path, f'{self.exp_name}_conv1_weights.txt')
        with open(weight_log_path, 'ab') as f:
            np.savetxt(f, weights.flatten(), header=model_status, comments='')
        print(f'{model_status} weight saved to {weight_log_path}')

    def set_model(self, current_model):
        self.model = current_model

    def get_status_dict(self):
        return self.status_dict

def get_recorder(configs, model):
    """
    create and return an experiment_recorder object
    """
    return experiment_recorder(configs, model)

# ########### Util Functions #############

def check_path(path):
    """
    Check if a path exists, if not, create it.
    Args:
        path (str): The path to check or create.
    Returns:
        bool: True if the path exists or was successfully created, False otherwise.
    """
    if os.path.exists(path):
        return True
    else:
        try:
            os.makedirs(path)
            return True
        except Exception as e:
            print(f"Error creating path {path}: {e}")
            return False

def read_json(path):
    """read a json file from the given path"""
    if os.path.isfile(path):
        with open(path) as json_file:
            data = json.load(json_file)
        return data
    else:
        raise FileNotFoundError(f"file doesn't exist: {path}")

def read_json_in_dir(root_dir, file_name):
    path = os.path.join(root_dir, file_name)
    return read_json(path)

def write_to_json(path, data):
    with open(path, "w") as outfile:
        json.dump(data, outfile)

def write_to_json_in_dir(root_dir, file_name, data):
    path = os.path.join(root_dir, file_name)
    write_to_json(path, data)

def log_to_file(path, log_str):
    """append log_str to the file at path"""
    with open(path, 'a') as f:
        f.write(log_str + '\n')

def log_to_file_in_dir(root_dir, file_name, log_str):
    path = os.path.join(root_dir, file_name)
    log_to_file(path, log_str)

def get_cuda_device_name():
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        return torch.cuda.get_device_name(device)
    else:
        return 'cpu'
