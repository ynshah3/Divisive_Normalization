"""
Evaluate a trained model on one or more image-folder datasets.

This script reads configs/config_test.json, which defines
- model.load_path: the checkpoint to be tested (e.g. run/<exp_name>/<exp_name>_best_model.pth)
- model.*: the exact architecture config the checkpoint was trained with
- data.path: root folder of the datasets to be tested
- testing.result_path: CSV file the results are written to

data.path should have this structure (each dataset is a torchvision ImageFolder):

- Datasets
    - Dataset to be tested 1
        - Class 1
        - Class 2
        ...
    - Dataset to be tested 2
        ...
    ...

The model is tested on each dataset and the loss / top-1 / top-5 accuracies
are saved as a CSV.

******************How to run******************

python3 experiments/test_model.py *<key1-key2=value pairs>

e.g.
python3 experiments/test_model.py model-load_path=run/exp/exp_best_model.pth data-path=/path/to/datasets

"""
import sys
import os
# append the repository root to the path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT)
import copy
import pandas as pd

from modules.utils.read_config import read_config_in_dir, change_config
from modules.data.get_dataloaders import get_dataloaders
from modules.network.get_model import load_model
from modules.test.get_tester import get_tester, prepare_tester

def get_folders(root_path):
    # map each sub-directory name of root_path to its full path
    paths_dict = {}

    for folder in sorted(os.listdir(root_path)):
        path = os.path.join(root_path, folder)
        if os.path.isdir(path):
            paths_dict[folder] = path

    return paths_dict

if __name__ == '__main__':

    args = sys.argv[1:]

    # Read the config
    config_dict = read_config_in_dir(os.path.join(ROOT, 'configs'), 'config_test.json')
    config_dict = change_config(args, config_dict)

    path_dicts = get_folders(config_dict['data']['path'])
    if not path_dicts:
        raise FileNotFoundError(f"No dataset folders found under {config_dict['data']['path']}")

    results = {}
    for key in path_dicts:
        new_config = copy.deepcopy(config_dict)
        new_config['data']['path'] = path_dicts[key]

        _, _, test_loader = get_dataloaders(new_config['data'])
        model = load_model(config_dict['model'])

        args_testing, model, criterion, loader = prepare_tester(config_dict, model, test_loader)
        tester = get_tester(args_testing, model, criterion, loader)

        test_loss, test_acc, test_acc_top5 = tester.test()
        print(f"{key}: loss={test_loss:.4f}, top1={test_acc:.2f}, top5={test_acc_top5:.2f}")

        results[key] = [test_loss, test_acc, test_acc_top5]

        del tester, model, test_loader

    # Save the results as a CSV
    results_df = pd.DataFrame.from_dict(results, orient='index').sort_index().rename(columns={0: 'loss', 1: 'acc_top_1', 2: 'acc_top_5'})
    result_path = config_dict['testing']['result_path']
    if os.path.dirname(result_path):
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
    results_df.to_csv(result_path)
    print(f"Results saved to {result_path}")
