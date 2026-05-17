import tensorflow as tf
class Metrics:
    """Class to encapsulate all the metrics used for model evaluation."""
    
    def __init__(self):
        self.metrics = [
            tf.keras.metrics.BinaryCrossentropy(name='cross entropy'),  # same as model's loss
            tf.keras.metrics.MeanSquaredError(name='Brier score'),
            tf.keras.metrics.TruePositives(name='tp'),
            tf.keras.metrics.FalsePositives(name='fp'),
            tf.keras.metrics.TrueNegatives(name='tn'),
            tf.keras.metrics.FalseNegatives(name='fn'),
            tf.keras.metrics.BinaryAccuracy(name='accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.AUC(name='prc', curve='PR'), # precision-recall curve
        ]
    def get_metrics(self):
        return self.metrics