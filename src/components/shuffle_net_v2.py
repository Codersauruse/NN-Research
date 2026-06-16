import tensorflow as tf
from tensorflow import keras
layers = keras.layers
models = keras.models
from utils import data_augmentation

class ChannelShuffle(layers.Layer):
    """Custom Keras layer to perform channel shuffle operation for ShuffleNetV2."""
    
    def __init__(self, groups=2, **kwargs):
        super(ChannelShuffle, self).__init__(**kwargs)
        self.groups = groups

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        num_channels = inputs.shape[-1]
        channels_per_group = num_channels // self.groups
        
        # Reshape: (batch, height, width, groups, channels_per_group)
        x = tf.reshape(inputs, [-1, height, width, self.groups, channels_per_group])
        
        # Transpose: Swap groups and channels_per_group channels
        x = tf.transpose(x, [0, 1, 2, 4, 3])
        
        # Flatten back: (batch, height, width, num_channels)
        x = tf.reshape(x, [-1, height, width, num_channels])
        return x

    def get_config(self):
        config = super(ChannelShuffle, self).get_config()
        config.update({"groups": self.groups})
        return config

def shufflenet_unit(inputs, out_channels, stride, groups=2):
    """A standard ShuffleNetV2 block unit."""
    in_channels = inputs.shape[-1]
    bottleneck_channels = out_channels // 2
    
    if stride == 1:
        # Split input into two halves along channel axis
        x1, x2 = tf.split(inputs, num_or_size_splits=2, axis=-1)
        
        # Branch 2: Convolution operations (depthwise + pointwise)
        x2 = layers.Conv2D(bottleneck_channels, kernel_size=1, padding='same', use_bias=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)
        
        x2 = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        
        x2 = layers.Conv2D(bottleneck_channels, kernel_size=1, padding='same', use_bias=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)
        
        # Concat branches
        out = layers.Concatenate(axis=-1)([x1, x2])
    else:
        # Stride = 2: Downsamping unit (no channel splitting, double branches)
        # Branch 1: Downsampling path
        x1 = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(inputs)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Conv2D(bottleneck_channels, kernel_size=1, padding='same', use_bias=False)(x1)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)
        
        # Branch 2: Feature path
        x2 = layers.Conv2D(bottleneck_channels, kernel_size=1, padding='same', use_bias=False)(inputs)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)
        
        x2 = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        
        x2 = layers.Conv2D(bottleneck_channels, kernel_size=1, padding='same', use_bias=False)(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)
        
        # Concat branches
        out = layers.Concatenate(axis=-1)([x1, x2])
        
    # Channel Shuffle to mix feature maps
    out = ChannelShuffle(groups)(out)
    return out

class ShuffleNetV2:
    """ShuffleNetV2 (1.0x) model with custom classification head for chest X-ray classification."""

    def __init__(self, img_height, img_width, rescale=True, dropout_rate=0.2, dense_units=128, *args, **kwargs):
        self.img_height = img_height
        self.img_width = img_width
        self.rescale = rescale
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units

    def build_model(self):
        """Build ShuffleNetV2 model architecture with data augmentation layer."""
        data_aug_layer = data_augmentation.get_data_agumentation(rescale=self.rescale)
        
        inputs = layers.Input(shape=(self.img_height, self.img_width, 3))
        x = data_aug_layer(inputs)
        
        # Entry Flow (standard Conv1 + Pool)
        x = layers.Conv2D(24, kernel_size=3, strides=2, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=3, strides=2, padding='same')(x)
        
        # Stage 2: Repeat units (ShuffleNetV2-1.0x block channels: 116)
        x = shufflenet_unit(x, out_channels=116, stride=2)
        x = shufflenet_unit(x, out_channels=116, stride=1)
        x = shufflenet_unit(x, out_channels=116, stride=1)
        x = shufflenet_unit(x, out_channels=116, stride=1)
        
        # Stage 3 (ShuffleNetV2-1.0x block channels: 232)
        x = shufflenet_unit(x, out_channels=232, stride=2)
        for _ in range(7):
            x = shufflenet_unit(x, out_channels=232, stride=1)
        
        # Stage 4 (ShuffleNetV2-1.0x block channels: 464)
        x = shufflenet_unit(x, out_channels=464, stride=2)
        x = shufflenet_unit(x, out_channels=464, stride=1)
        x = shufflenet_unit(x, out_channels=464, stride=1)
        x = shufflenet_unit(x, out_channels=464, stride=1)
        
        # Final Conv (Conv5 - 1024 filter expansion)
        x = layers.Conv2D(1024, kernel_size=1, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # Global Average Pooling & Classification Head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(self.dense_units, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = models.Model(inputs, outputs)
        return model
