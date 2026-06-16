import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

def get_last_conv_layer_name(model):
    """
    Finds the name of the last convolutional layer in the model.
    If the model contains a base model nested inside it, it searches inside the base model.
    """
    # 1. Check if model is a Sequential model containing a nested base model (like our MobileNet models)
    for layer in reversed(model.layers):
        if hasattr(layer, 'layers'):  # Nested base model (e.g. tf.keras.applications.MobileNetV3Small)
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D) or 'conv' in sub_layer.name.lower():
                    return layer.name, sub_layer.name
        elif isinstance(layer, tf.keras.layers.Conv2D) or 'conv' in layer.name.lower():
            return None, layer.name
            
    # Fallbacks for specific architectures if automatic check fails
    model_name = model.name.lower()
    if 'mobilenetv3' in model_name:
        return 'MobilenetV3small', 'Conv_1'
    elif 'mobilenetv2' in model_name:
        return 'mobilenetv2_1.00_224', 'Out_project'
    
    raise ValueError("Could not automatically locate the convolutional layer in the model.")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, base_model_name=None, target_class=1):
    """
    Generates a Grad-CAM heatmap for a given image.
    
    Args:
        img_array: Preprocessed image batch (1, H, W, C)
        model: The outer model
        last_conv_layer_name: Name of the convolutional layer to inspect
        base_model_name: Name of the nested base model, if applicable
        target_class: Target class index to explain (0 for Normal, 1 for Pneumonia)
    """
    # If base model is nested, we need to extract intermediate layers
    if base_model_name:
        base_model = model.get_layer(base_model_name)
        
        # Create a model that outputs the last conv layer activations of the base model
        grad_model = tf.keras.models.Model(
            inputs=[base_model.input],
            outputs=[base_model.get_layer(last_conv_layer_name).output, base_model.output]
        )
    else:
        # If it's a flat model
        grad_model = tf.keras.models.Model(
            inputs=[model.input],
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )

    # Record operations for gradient calculation
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        
        # If base_model_name is present, we need to pass the base model's outputs
        # through the remaining layers of the outer classification head
        if base_model_name:
            # Reconstruct outer head predictions from base model outputs
            # outer model layers structure: [data_augmentation, base_model, GAP, Dense, Dropout, Dense(Sigmoid)]
            x = preds
            # Apply GAP and dense classification layers of the outer model
            start_idx = model.layers.index(base_model) + 1
            for layer in model.layers[start_idx:]:
                x = layer(x)
            class_channel = x[:, 0]
        else:
            class_channel = preds[:, 0]

        # If target class is Normal (0), we explain the probability of being Normal (1 - Pneumonia_prob)
        if target_class == 0:
            class_channel = 1.0 - class_channel

    # Calculate gradients of the class score with respect to the last conv layer activation maps
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # Average the gradients spatially (mean across width and height) to get channel weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel in the feature map by its channel weight importance
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU (we only care about positive influences on target class) and normalize
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()

def make_scorecam_heatmap(img_array, model, last_conv_layer_name, base_model_name=None, target_class=1):
    """
    Generates a Score-CAM heatmap (gradient-free).
    Weights each activation map based on its forward-pass inference score.
    """
    if base_model_name:
        base_model = model.get_layer(base_model_name)
        # Model that outputs activations
        features_model = tf.keras.models.Model(inputs=[base_model.input], outputs=[base_model.get_layer(last_conv_layer_name).output])
        features = features_model(img_array).numpy()[0]  # shape: (H_conv, W_conv, C)
    else:
        features_model = tf.keras.models.Model(inputs=[model.input], outputs=[model.get_layer(last_conv_layer_name).output])
        features = features_model(img_array).numpy()[0]

    # Get input dimensions
    img_h, img_w = img_array.shape[1], img_array.shape[2]
    
    # Initialize empty heatmap
    score_cam = np.zeros(features.shape[:2], dtype=np.float32)
    
    # Normalize features and run forward passes to get activation map weights
    num_channels = features.shape[-1]
    masked_imgs = []
    
    # Pre-generate all masked images for batching
    for i in range(num_channels):
        activation_map = features[:, :, i]
        
        # Upsample activation map to input size
        if np.max(activation_map) > 0:
            activation_map = (activation_map - np.min(activation_map)) / (np.max(activation_map) - np.min(activation_map))
        upsampled_map = cv2.resize(activation_map, (img_w, img_h))
        
        # Mask the original image
        masked_img = img_array[0] * np.expand_dims(upsampled_map, axis=-1)
        masked_imgs.append(masked_img)
        
    # Convert list to array: shape (num_channels, H_img, W_img, 3)
    masked_imgs = np.array(masked_imgs, dtype=np.float32)
    
    # Run batch inference (batch_size=32)
    preds = model.predict(masked_imgs, batch_size=32, verbose=0)
    scores = preds[:, 0]
    
    # Adjust score if target class is Normal (0)
    if target_class == 0:
        scores = 1.0 - scores
        
    # Weight the features by the scores
    for i in range(num_channels):
        score_cam += scores[i] * features[:, :, i]
        
    # Apply ReLU and normalize
    score_cam = np.maximum(score_cam, 0)
    if np.max(score_cam) > 0:
        score_cam = score_cam / np.max(score_cam)
        
    return score_cam

def overlay_heatmap(img_path, heatmap, intensity=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlays the heatmap on the original chest X-ray image.
    """
    # Load original image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    
    # Convert heatmap to 0-255 scale
    heatmap_colored = np.uint8(255 * heatmap_resized)
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_colored, colormap)
    
    # Combine original image and colored heatmap
    overlayed_img = heatmap_colored * intensity + img
    overlayed_img = np.clip(overlayed_img, 0, 255).astype(np.uint8)
    
    # Convert BGR (OpenCV default) to RGB
    overlayed_img = cv2.cvtColor(overlayed_img, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return original_rgb, overlayed_img
