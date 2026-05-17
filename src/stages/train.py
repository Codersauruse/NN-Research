from os import name
import argparse
import json
from components.efficient_net_lite0 import EfficientNetLite0
from utils import load_params
from components.mobile_net_v3 import MobileNetV3
from utils import load_data # import the module
from utils.prepare_model import prepare_model # import the function
from utils.data_utils import get_class_weights, early_stopping, reduce_lr # import the functions
from components.metrics import Metrics
import tensorflow as tf





def train_model(model,params):
    """Train the model using the provided parameters."""
    
    active_model = params.active_model
    model_params = getattr(params.models, active_model) 
    
    data_list = load_data(
        file_path=params.common.data_path,
        image_size=params.common.image_size,
        batch_size=params.common.batch_size,
        seed=params.common.seed
    )
    train_data = data_list[0]
    val_data = data_list[1]

    class_weight = get_class_weights(params.common.data_path)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=params.common.learning_rate),
        loss=params.common.loss,
        metrics=Metrics().get_metrics()
    )
    history = model.fit(
        train_data,
        epochs=params.common.epochs,
        validation_data=val_data,
        class_weight=class_weight,
        callbacks=[early_stopping(), reduce_lr()]
     )
    model.save_weights(model_params.saved_model_path)
    
    # Save training history to a JSON file alongside the model
    with open(f"{model_params.training_results}/train_history.json", "w") as f:
        json.dump(history.history, f)
        
    

if __name__ == "__main__":
    args_parser = argparse.ArgumentParser(description="Train a model")
    args_parser.add_argument('--config', dest='config', required=True)
    args = args_parser.parse_args()
    params_path = args.config
    params = load_params(params_path) 
    model = prepare_model(params)
    train_model(model, params)
