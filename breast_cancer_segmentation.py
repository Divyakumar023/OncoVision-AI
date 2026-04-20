import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2, os
from sklearn.model_selection import train_test_split

np.random.seed(42)
tf.random.set_seed(42)

# ==============================================================================
# DATA LOADING (STABILIZED)
# ==============================================================================
def load_data(data_path, size=(256, 256)):
    X, y = [], []

    # Filter categories
    for cat in ['benign', 'malignant']:
        folder = os.path.join(data_path, cat)

        if not os.path.exists(folder):
            continue

        for f in os.listdir(folder):
            if "_mask" in f or not f.endswith(".png"):
                continue

            img_path = os.path.join(folder, f)
            mask_path = os.path.join(folder, f.replace(".png", "_mask.png"))

            if not os.path.exists(mask_path):
                continue

            img = cv2.imread(img_path, 0)
            mask = cv2.imread(mask_path, 0)

            if img is None or mask is None:
                continue

            # ✅ FIX 2: NORMALIZATION
            img = cv2.resize(img, size).astype(np.float32) / 255.0
            mask = cv2.resize(mask, size)
            mask = (mask > 127).astype(np.float32)

            # Filter small masks
            if np.sum(mask) < 50:
                continue

            X.append(img)
            y.append(mask)

    # ✅ FIX 1: DTYPE CONSISTENCY
    return np.array(X, dtype=np.float32)[...,None], np.array(y, dtype=np.float32)[...,None]


# ==============================================================================
# U-NET ARCHITECTURE
# ==============================================================================
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(f, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_unet():
    inp = layers.Input((256, 256, 1))

    c1 = conv_block(inp, 32)
    p1 = layers.MaxPool2D()(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPool2D()(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPool2D()(c3)

    c4 = conv_block(p3, 256)

    u1 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(c4)
    u1 = layers.concatenate([u1, c3])
    c5 = conv_block(u1, 128)

    u2 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(c5)
    u2 = layers.concatenate([u2, c2])
    c6 = conv_block(u2, 64)

    u3 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(c6)
    u3 = layers.concatenate([u3, c1])
    c7 = conv_block(u3, 32)

    out = layers.Conv2D(1, 1, activation='sigmoid')(c7)

    return keras.Model(inp, out)


# ==============================================================================
# LOSS & METRICS (STABILIZED)
# ==============================================================================
def dice_coefficient(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * inter + 1e-6) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + 1e-6)

def focal_tversky_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1 - y_pred))

    tversky = (tp + 1e-6) / (tp + 0.7*fp + 0.3*fn + 1e-6)
    return tf.pow((1 - tversky), 0.75)


# ==============================================================================
# AUGMENTATION (NUMPY BASED - NO TF CRASH)
# ==============================================================================
def augment_batch(X, y):
    X_aug, y_aug = [], []
    for i in range(len(X)):
        img, mask = X[i], y[i]

        if np.random.rand() > 0.5:
            img = np.fliplr(img)
            mask = np.fliplr(mask)

        if np.random.rand() > 0.5:
            angle = np.random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((128,128), angle, 1)
            img = cv2.warpAffine(img, M, (256,256))[...,None]
            mask = cv2.warpAffine(mask, M, (256,256))[...,None]

        X_aug.append(img)
        y_aug.append(mask)

    return np.array(X_aug, dtype=np.float32), np.array(y_aug, dtype=np.float32)


# ==============================================================================
# MAIN TRAINING LOOP (STABILIZED)
# ==============================================================================
if __name__ == "__main__":
    print("\n🚀 Starting Stabilized Segmentation Training...")
    
    # Data Preparation
    X, y = load_data("Dataset_BUSI_with_GT")
    print(f"Dataset Loaded: {X.shape} images, {y.shape} masks")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    # Model Build & Compile
    model = build_unet()
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss=focal_tversky_loss,
        metrics=[dice_coefficient]
    )

    # ✅ MANUAL TRAINING LOOP (Task 4)
    print("\n🔥 Starting Manual Epochs...")
    for epoch in range(80):
        Xb, yb = augment_batch(X_train, y_train)
        model.fit(
            Xb, yb,
            validation_data=(X_test, y_test),
            epochs=1,
            batch_size=8,
            verbose=1
        )

    # ✅ FINAL SAVE (Task 7)
    model.save("best_segmentation_model.h5")
    print("\n✅ SEGMENTATION TRAINED & SAVED: best_segmentation_model.h5")
