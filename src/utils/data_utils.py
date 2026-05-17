import os
import tensorflow as tf

def get_class_weights(file_path: str):
    """ 
    get class weights to handle class inmbalance
    Args:
        file_path (str): path to the csv file containing the data
    """
    train_dir = f"{file_path}/train"
    class_names = ['NORMAL', 'PNEUMONIA']
    counts = [len(os.listdir(os.path.join(train_dir, name))) for name in class_names]

    normal_images = counts[0]
    pneumonia_images = counts[1]

    total_images = normal_images + pneumonia_images
    weight_for_0 = (1/normal_images) * (total_images/2.0)
    weight_for_1 = (1/pneumonia_images) * (total_images/2.0)
    class_weight = {0: weight_for_0, 1: weight_for_1}

    return class_weight



def early_stopping(es_monitor='val_loss', es_patience=5, es_restore_best_weights=True):
  """Early stopping callback to prevent overfitting"""

  return tf.keras.callbacks.EarlyStopping(
      monitor=es_monitor,
      patience=es_patience,
      restore_best_weights=es_restore_best_weights
  )

def reduce_lr(rp_monitor='val_loss', rp_patience=5, rp_min_lr=0.0001, rp_factor=0.2):
    """Reduce learning rate when validation loss plateaus"""

    return tf.keras.callbacks.ReduceLROnPlateau(
        monitor=rp_monitor,
        factor=rp_factor,
        patience=rp_patience,
        min_lr=rp_min_lr
    )