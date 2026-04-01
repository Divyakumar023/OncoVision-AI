import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score

np.random.seed(42)
tf.random.set_seed(42)

def load_data(data_path, img_size=(256, 256)):
    images = []
    masks = []

    categories = ['benign', 'malignant']

    for category in categories:
        category_path = os.path.join(data_path, category)
        if not os.path.exists(category_path):
            continue

        for file in os.listdir(category_path):
            if file.endswith(".png") and "_mask" not in file:

                image_path = os.path.join(category_path, file)
                mask_path = os.path.join(category_path, file.replace(".png", "_mask.png"))

                if not os.path.exists(mask_path):
                    continue

                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, img_size) / 255.0

                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                mask = cv2.resize(mask, img_size)
                mask = (mask > 127).astype(np.uint8)

                images.append(img)
                masks.append(mask)

    images = np.array(images, dtype=np.float32)[..., np.newaxis]
    masks = np.array(masks, dtype=np.float32)[..., np.newaxis]

    return images, masks

def conv_block(input_tensor, num_filters):
    x = layers.Conv2D(num_filters, 3, padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(num_filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def build_unet(input_shape=(256, 256, 1)):
    """
    Improved U-Net architecture with Batch Normalization and Dropout
    to enhance mask quality and prevent overfitting.
    """
    inputs = layers.Input(input_shape)

    # Downsampling
    b1 = conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(b1)
    p1 = layers.Dropout(0.2)(p1)

    b2 = conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(b2)
    p2 = layers.Dropout(0.2)(p2)

    b3 = conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(b3)
    p3 = layers.Dropout(0.3)(p3)

    b4 = conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(b4)
    p4 = layers.Dropout(0.3)(p4)

    # Bottleneck
    b5 = conv_block(p4, 1024)
    b5 = layers.Dropout(0.4)(b5)

    # Upsampling
    u1 = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(b5)
    u1 = layers.concatenate([u1, b4])
    u1 = layers.Dropout(0.3)(u1)
    b6 = conv_block(u1, 512)

    u2 = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(b6)
    u2 = layers.concatenate([u2, b3])
    u2 = layers.Dropout(0.3)(u2)
    b7 = conv_block(u2, 256)

    u3 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(b7)
    u3 = layers.concatenate([u3, b2])
    u3 = layers.Dropout(0.2)(u3)
    b8 = conv_block(u3, 128)

    u4 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(b8)
    u4 = layers.concatenate([u4, b1])
    u4 = layers.Dropout(0.2)(u4)
    b9 = conv_block(u4, 64)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(b9)
    return keras.Model(inputs, outputs)

# === LOSS FUNCTIONS ===

def dice_coefficient(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )

def dice_loss(y_true, y_pred):
    return 1 - dice_coefficient(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    """
    Weighted Loss function combining Binary Crossentropy (BCE) and Dice Loss.
    """
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce) # Fix: reduced BCE to a scalar
    return bce + dice_loss(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    union = tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

if __name__ == "__main__":
    
    data_path = "Dataset_BUSI_with_GT"
    print("Loading Image Data...")
    images, masks = load_data(data_path)
    
    print(f"Loaded {len(images)} valid images and masks.")

    # Data Validation Sanity Check
    if len(images) > 0:
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title('Sanity Check: Image')
        plt.imshow(images[0].squeeze(), cmap='gray')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title('Sanity Check: Mask Overlay')
        plt.imshow(images[0].squeeze(), cmap='gray')
        plt.imshow(masks[0].squeeze(), alpha=0.5, cmap='Reds')
        plt.axis('off')
        plt.savefig('sanity_check.png')
        plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        images, masks, test_size=0.2, random_state=42
    )

    model = build_unet()

    optimizer = keras.optimizers.Adam(learning_rate=1e-4) # Start with smaller custom LR
    
    model.compile(
        optimizer=optimizer,
        loss=bce_dice_loss, # Utilize the combined loss function
        metrics=['accuracy', dice_coefficient, iou_coef]
    )

    # Callbacks configuration for long training
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            "best_segmentation_model.h5", 
            save_best_only=True, 
            monitor='val_dice_coefficient', 
            mode='max',
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_dice_coefficient',
            factor=0.5,
            patience=5,
            mode='max',
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_dice_coefficient',
            patience=15,
            mode='max',
            restore_best_weights=True,
            verbose=1
        )
    ]

    print("Beginning Training...")
    # Increase Epochs gradually (max 100, but early stopping will halt if converged)
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=8,
        validation_data=(X_test, y_test),
        callbacks=callbacks
    )

    print("Generating validation predict...")
    y_pred = model.predict(X_test, verbose=0)
    
    print(f"Prediction min: {np.min(y_pred):.4f}, max: {np.max(y_pred):.4f}")
    
    threshold = 0.3
    y_pred_binary = (y_pred > threshold).astype(np.uint8)
    
    print(f"Ground Truth Unique: {np.unique(y_test)}")
    print(f"Mask unique values: {np.unique(y_pred_binary)}")

    y_true_flat = y_test.flatten()
    y_pred_flat = y_pred_binary.flatten()

    pixel_accuracy = np.mean(y_true_flat == y_pred_flat)

    precision = precision_score(y_true_flat, y_pred_flat, zero_division=0)
    recall = recall_score(y_true_flat, y_pred_flat, zero_division=0)

    intersection = np.sum(y_true_flat * y_pred_flat)
    dice = (2 * intersection) / (np.sum(y_true_flat) + np.sum(y_pred_flat) + 1e-7)

    union = np.sum(y_true_flat) + np.sum(y_pred_flat) - intersection
    iou = intersection / (union + 1e-7)

    print("\nFINAL METRIC SUMMARY")
    print("========================================")
    print(f"Dice Score:       {dice:.4f}")
    print(f"IoU Score:        {iou:.4f}")
    print(f"Precision:        {precision:.4f}")
    print(f"Recall:           {recall:.4f}")
    print(f"Pixel Accuracy:   {pixel_accuracy:.4f}")
    print("========================================\n")

    # Save visualization 
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['dice_coefficient'], label='Train Dice')
    plt.plot(history.history['val_dice_coefficient'], label='Val Dice')
    plt.title('Segmentation Performance')
    plt.ylabel('Dice Score')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.savefig('final_segmentation_graph.png')
    plt.close()
    print("Saved training plot as 'final_segmentation_graph.png'")

    # Prediction Visualizations
    num_samples = min(5, len(X_test))
    if num_samples > 0:
        main_fig = plt.figure(figsize=(16, 4 * num_samples))
        for i in range(num_samples):
            plt.figure(main_fig.number)
            # Original Image
            plt.subplot(num_samples, 4, i * 4 + 1)
            plt.title('Original Image')
            plt.imshow(X_test[i].squeeze(), cmap='gray')
            plt.axis('off')

            # Ground Truth Mask
            plt.subplot(num_samples, 4, i * 4 + 2)
            plt.title('Ground Truth Mask')
            plt.imshow(y_test[i].squeeze(), cmap='gray')
            plt.axis('off')

            # Predicted Mask
            plt.subplot(num_samples, 4, i * 4 + 3)
            plt.title('Predicted Mask')
            plt.imshow(y_pred_binary[i].squeeze(), cmap='gray')
            plt.axis('off')

            # Overlay
            plt.subplot(num_samples, 4, i * 4 + 4)
            plt.title('Overlay')
            plt.imshow(X_test[i].squeeze(), cmap='gray')
            plt.imshow(y_pred_binary[i].squeeze(), cmap='Reds', alpha=0.5)
            plt.axis('off')

            # Save individual overlay
            overlay_fig = plt.figure(figsize=(6, 6))
            plt.title(f'Tumor Overlay - Sample {i+1}')
            plt.imshow(X_test[i].squeeze(), cmap='gray')
            plt.imshow(y_pred_binary[i].squeeze(), cmap='Reds', alpha=0.5)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(f"overlay_result_{i}.png", bbox_inches='tight')
            plt.close(overlay_fig)
            
            # Switch back to the main figure
            plt.figure(main_fig.number)

        plt.tight_layout()
        plt.savefig('segmentation_results.png')
        plt.close(main_fig)
        print("Saved 'segmentation_results.png'")
        
    print("Model Evaluation Completed Successfully ✅")