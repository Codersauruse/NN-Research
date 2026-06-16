import argparse
import json


from utils.data_load import load_data
from utils.load_params import load_params
from utils.prepare_model import prepare_model # import the function
from components.metrics import Metrics
import os

def test_model(params):
    """Test the trained model using test data."""

    active_model = params.active_model
    model_params = getattr(params.models, active_model)

    data_list = load_data(
        file_path=params.common.data_path,
        image_size=params.common.image_size,
        batch_size=params.common.batch_size,
        seed=params.common.seed
    )
    test_data = data_list[2]
    model = prepare_model(params)
    model.build((None, params.common.image_size, params.common.image_size, 3))
    model.load_weights(model_params.saved_model_path)
    
    # In Keras/TensorFlow, model must be compiled before calling evaluate
    model.compile(
        loss=params.common.loss,
        metrics=Metrics().get_metrics()
    )
    
    test_history = model.evaluate(test_data)
    test_history = [float(x) for x in test_history]

    os.makedirs(model_params.testing_results, exist_ok=True)
    with open(f"{model_params.testing_results}/test_history.json", "w") as f:
        json.dump(test_history, f)
    





if __name__ == "__main__":
    args_parser = argparse.ArgumentParser(description="Test the model")
    args_parser.add_argument('--config', dest='config', required=True)
    args = args_parser.parse_args()
    params_path = args.config
    params = load_params(params_path) 
    test_model(params)