from dulwich import config
import yaml
from box import ConfigBox#using config box we can acess the parameters by dot notation instead of using dictionary key access. for example params.common.image_size instead of params['common']['image_size']

#load params called in dvc.yaml file which is located on parent directory.
#so with open function need file path that relative to where the command executed.
#in here we don't need file path that relative to load params file.
def load_params(params_path) -> ConfigBox:
    """
    Load parameters from a YAML file and return them as a ConfigBox object.

    Args:
        params_path (str): The path to the YAML configuration file.
        """
    try:
        with open(params_path, 'r') as f:
            config = yaml.safe_load(f)
            params = ConfigBox(config)
        return params
    except FileNotFoundError:
        raise FileNotFoundError("The configuration file was not found.")
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing the configuration file: {e}")

