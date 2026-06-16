import tensorflow as tf
def get_data_agumentation(rescale :bool) -> tf.keras.Sequential:
    """
    Returns a data augmentation layer as a Keras Sequential model.
    """

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
        #tf.keras.layers.Resizing(img_height,img_width), --> done in the image loading part
        get_preprocessing_layer(rescale)  #--> v3 model already has pre processing layer doing this
    ])
    return data_augmentation

class IdentityLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        return inputs

def get_preprocessing_layer(rescale: bool) -> tf.keras.layers.Layer:
    """
    Returns a preprocessing layer for the model. If rescale is True, it includes a Rescaling layer.
    """
    if rescale:
        return tf.keras.layers.Rescaling(1./255)
    else:
        return IdentityLayer()  # Identity layer if no rescaling is needed