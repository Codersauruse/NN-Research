import tensorflow as tf
from tensorflow import keras
layers = keras.layers
models = keras.models
from utils import data_augmentation

class MobileNetV2:
    """MobileNetV2 model with a classification head for binary classification."""

    def __init__(self, img_height, img_width, rescale=True, dropout_rate=0.2, dense_units=128, *args, **kwargs):
        self.img_height = img_height
        self.img_width = img_width
        self.rescale = rescale
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        
    def build_model(self):
        """Build the MobileNetV2 model with a classification head."""

        data_aug_layer = data_augmentation.get_data_agumentation(rescale=self.rescale)
        mobile_net_v2 = tf.keras.applications.MobileNetV2(
            input_shape=(self.img_height, self.img_width, 3),
            include_top=False,
            weights='imagenet'
        )
        mobile_net_v2.trainable = False
        
        mobile_net_v2_with_classification_head = models.Sequential([
            data_aug_layer,
            mobile_net_v2,
            layers.GlobalAveragePooling2D(),
            layers.Dense(self.dense_units, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(1, activation='sigmoid')
        ])
        return mobile_net_v2_with_classification_head
