from components.efficient_net_lite0 import EfficientNetLite0
from components.mobile_net_v3 import MobileNetV3
from components.mobile_net_v2 import MobileNetV2
from components.shuffle_net_v2 import ShuffleNetV2

MODEL_REGISTRY = {
    "MobileNetV3": MobileNetV3,
    "MobileNetV2": MobileNetV2,
    "ShuffleNet": ShuffleNetV2,
    "EfficientNet": EfficientNetLite0,
}

def prepare_model(params):

    active_model = params.active_model
    model_class = MODEL_REGISTRY.get(active_model)
    if not model_class:
        raise ValueError(f"Model {params.active_model} is not supported.")

    model_params = getattr(params.models, active_model)#Basic Access:   getattr(person, "age") is the same as person.age    
    
    model = model_class(
        img_height=params.common.image_size,
        img_width=params.common.image_size,
        rescale=model_params.rescale,
        dropout_rate=params.common.dropout_rate,
        dense_units=params.common.dense_units
    )
    return model.build_model()

