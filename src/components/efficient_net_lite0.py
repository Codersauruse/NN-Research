import tensorflow as tf
import tensorflow_hub as tfhub
from tensorflow import keras
from utils import data_augmentation

class EfficientNetLite0:
    """EfficientNetLite0 model with a classification head for binary classification."""

    def __init__(self, img_height, img_width, rescale=False, dropout_rate=0.2, dense_units=128, *args, **kwargs):
        self.img_height = img_height
        self.img_width = img_width
        self.rescale = rescale
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units

    def build_model(self):
        """Build the EfficientNetLite0 model with a classification head."""

        data_aug_layer = data_augmentation.get_data_agumentation(rescale=self.rescale)
        base_model = tfhub.KerasLayer(
            "https://tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2",
            trainable=False,

        )
        inputs = keras.Input(shape=(self.img_height, self.img_width, 3))
        x = data_aug_layer(inputs)
        x = base_model(x)                              # outputs (batch, 1280)
        x = keras.layers.Dense(self.dense_units, activation='relu')(x)
        x = keras.layers.Dropout(self.dropout_rate)(x)
        outputs = keras.layers.Dense(1, activation='sigmoid')(x)

        base_model_with_classification_head = keras.Model(inputs, outputs)
        return base_model_with_classification_head