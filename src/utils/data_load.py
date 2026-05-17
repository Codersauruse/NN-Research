import os
import tensorflow as tf



def load_data(file_path: str,image_size: int,batch_size: int,seed: int) ->list:
    """
    Loads data from a given file path and returns a TensorFlow dataset.

    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    train_dir = os.path.join(file_path, 'train')
    test_dir = os.path.join(file_path, 'test')
    val_dir = os.path.join(file_path, 'val')

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode='binary'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode='binary'
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode='binary'
    )
    
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return [train_ds, val_ds, test_ds]
    