import tensorflow as tf
from tensorflow import keras
layers = keras.layers
models = keras.models
from utils import data_augmentation # import the module

class MobileNetV3:
    """MobileNetV3 model with a classification head for binary classification."""

    def __init__(self, img_height, img_width, rescale=False, dropout_rate=0.2, dense_units=128, *args, **kwargs):
        self.img_height = img_height
        self.img_width = img_width
        self.rescale = rescale
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        
    def build_model(self):
        """Build the MobileNetV3 model with a classification head."""

        data_aug_layer = data_augmentation.get_data_agumentation(rescale=self.rescale)
        mobile_net_v3 = tf.keras.applications.MobileNetV3Small(
            input_shape=(self.img_height, self.img_width, 3),
            include_top=False,
            weights='imagenet',
            include_preprocessing=True
        )
        mobile_net_v3.trainable = False
        mobile_net_v3_with_classification_head = models.Sequential([
            data_aug_layer,
            mobile_net_v3,
            layers.GlobalAveragePooling2D(),
            layers.Dense(self.dense_units, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(1, activation='sigmoid')
        ])
        return mobile_net_v3_with_classification_head
        
    