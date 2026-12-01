import os
import json

def read_config(path: str) -> dict:
    if os.path.isfile(path):
        with open(path) as json_file:
            data = json.load(json_file)
        return data
    else:
        raise FileNotFoundError(f"Config file doesn't exist: {path}")

def read_config_in_dir(root_dir: str, file_name: str) -> dict:
    path = os.path.join(root_dir, file_name)
    return read_config(path)

def _parse_value(value: str):
    # int -> float -> bool -> str
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    if value.lower() == 'true':
        return True
    if value.lower() == 'false':
        return False
    return value

def change_config(args, config_dict: dict) -> dict:
    """
    Override config entries from the command line.

    args: list of elements in format "key1-key2=0.001" (no spaces around '=').
          Nested keys are separated by '-', e.g. model-divnorm_specs-type=ours
    config_dict: dictionary of args/configs
    """
    for key_value in args:
        if '=' not in key_value:
            raise ValueError(f"Invalid override '{key_value}', expected format key1-key2=value")
        config_key, value = key_value.split('=', 1)
        keys = config_key.split('-')
        value = _parse_value(value)

        node = config_dict
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                raise KeyError(f"Unknown config section '{k}' in override '{key_value}'")
            node = node[k]
        if keys[-1] not in node:
            print(f"Warning: '{config_key}' is not in the config file; adding it.")
        node[keys[-1]] = value
        print(f"Config override: {config_key} = {value!r}")
    return config_dict
