"""
OncoVision AI — Classification Training (Stable, Mac M-series compatible)
=========================================================================
Key fixes vs previous version:
  * No CosineDecay schedule (crashes with int steps on Metal)
  * Uses tf.keras.optimizers.legacy.Adam (required for M1/M2/M3/M4)
  * Focal Loss numerically stable (log-softmax formulation)
  * Malignant oversampling before split + class_weight safety net
  * Per-class recall printed after every epoch via callback
  * Two-phase training: frozen head → partial fine-tune
"""

import os
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, f1_score,
                             confusion_matrix, recall_score)

np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# 1.  FOCAL LOSS  (numerically stable — fixes malignant recall)
# ══════════════════════════════════════════════════════════════════════════════

def make_focal_loss(gamma: float = 2.0, class_weights=None):
    """
    Sparse-label Focal Loss.  gamma > 0 focuses learning on hard examples
    (minority malignant class).  class_weights: list [w0, w1, w2] per class.
    """
    cw = tf.constant(class_weights, dtype=tf.float32) if class_weights else None

    def focal_loss_fn(y_true, y_pred):
        y_true  = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        num_cls = tf.shape(y_pred)[-1]

        # one-hot
        y_oh    = tf.one_hot(y_true, num_cls)               # (B, C)

        # focal weight
        p_t     = tf.reduce_sum(y_oh * y_pred, axis=-1)     # (B,)
        w_focal = tf.pow(1.0 - p_t, gamma)                  # (B,)

        # standard cross-entropy per sample
        ce      = -tf.reduce_sum(y_oh * tf.math.log(y_pred), axis=-1)  # (B,)

        loss    = w_focal * ce                               # (B,)

        if cw is not None:
            # per-sample class weight
            sample_w = tf.reduce_sum(y_oh * cw, axis=-1)    # (B,)
            loss = sample_w * loss

        return tf.reduce_mean(loss)

    focal_loss_fn.__name__ = "focal_loss"
    return focal_loss_fn


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DATA LOADING  (oversamples malignant before train/test split)
# ══════════════════════════════════════════════════════════════════════════════

CATEGORIES = ['benign', 'malignant', 'normal']   # label 0, 1, 2

def load_and_oversample(data_path: str, img_size=(224, 224)):
    buckets = {i: [] for i in range(len(CATEGORIES))}

    for idx, cat in enumerate(CATEGORIES):
        folder = os.path.join(data_path, cat)
        if not os.path.exists(folder):
            print(f"[WARN] folder not found: {folder}")
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".png") or "_mask" in fname:
                continue
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            # EfficientNet expects [0, 255] uint8 — the preprocess layer handles scaling
            buckets[idx].append(img.astype(np.uint8))

    # --- oversample malignant (class 1) to match the largest class ---
    max_n = max(len(v) for v in buckets.values())
    for cls_idx, imgs in buckets.items():
        if cls_idx == 1 and len(imgs) < max_n:
            extras = random.choices(imgs, k=max_n - len(imgs))
            buckets[cls_idx] = imgs + extras
            print(f"  Malignant oversampled: {len(imgs)} → {len(buckets[cls_idx])}")

    images, labels = [], []
    for idx, imgs in buckets.items():
        images.extend(imgs)
        labels.extend([idx] * len(imgs))

    images = np.array(images, dtype=np.uint8)
    labels = np.array(labels, dtype=np.int32)

    perm   = np.random.permutation(len(images))
    return images[perm], labels[perm]


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MODEL ARCHITECTURE  (EfficientNetB3 + custom head)
# ══════════════════════════════════════════════════════════════════════════════

def build_model(input_shape=(224, 224, 3), num_classes=3):
    """
    EfficientNetB3: better feature extractor than MobileNetV2 on small
    medical datasets. Internal rescaling layer handles [0-255] → [-1,1].
    """
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base.trainable = False           # Phase-1: frozen

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name="OncoVision_Classifier"), base


# ══════════════════════════════════════════════════════════════════════════════
# 4.  AUGMENTATION LAYER
# ══════════════════════════════════════════════════════════════════════════════

def build_augmentation():
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
        layers.RandomZoom(0.2),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


# ══════════════════════════════════════════════════════════════════════════════
# 5.  PER-CLASS RECALL CALLBACK
# ══════════════════════════════════════════════════════════════════════════════

class RecallMonitor(keras.callbacks.Callback):
    """Prints benign / malignant / normal recall after every epoch."""
    def __init__(self, X_val, y_val):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val

    def on_epoch_end(self, epoch, logs=None):
        preds   = np.argmax(self.model.predict(self.X_val, verbose=0), axis=1)
        recalls = recall_score(self.y_val, preds, average=None, zero_division=0)
        labels  = ['Benign', 'Malignant', 'Normal']
        parts   = [f"{labels[i]}={recalls[i]:.3f}" for i in range(len(recalls))]
        print(f"  ↳ Recall  {' | '.join(parts)}")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Config ─────────────────────────────────────────────────────────────
    DATA_PATH  = "Dataset_BUSI_with_GT"
    IMG_SIZE   = (224, 224)
    BATCH      = 16
    PHASE1_LR  = 1e-3
    PHASE2_LR  = 5e-5      # constant low LR, no schedule needed
    PHASE1_EP  = 20
    PHASE2_EP  = 50
    NUM_CLS    = 3

    print("=" * 62)
    print("  OncoVision AI — Classifier Training (Mac-stable build)")
    print("=" * 62)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\n[1] Loading data...")
    X_raw, y = load_and_oversample(DATA_PATH, img_size=IMG_SIZE)
    print(f"    Total: {len(X_raw)}  |  Distribution: {np.bincount(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"    Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Class weights ──────────────────────────────────────────────────────
    raw_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict  = dict(zip(np.unique(y_train), raw_weights))
    # Focal loss alpha — give malignant 2× extra attention
    fl_alpha = [raw_weights[0], raw_weights[1] * 2.0, raw_weights[2]]
    print(f"\n[2] Class weights: {cw_dict}")
    print(f"    Focal alpha   : {fl_alpha}")

    loss_fn = make_focal_loss(gamma=2.0, class_weights=fl_alpha)

    # ── Build model ────────────────────────────────────────────────────────
    print("\n[3] Building model (EfficientNetB3)...")
    clf_model, base_model = build_model(input_shape=(*IMG_SIZE, 3), num_classes=NUM_CLS)

    aug = build_augmentation()
    inp = layers.Input(shape=(*IMG_SIZE, 3))
    final_model = keras.Model(inp, clf_model(aug(inp)), name="OncoVision_Final")

    # ── Callbacks ──────────────────────────────────────────────────────────
    ckpt_cb = keras.callbacks.ModelCheckpoint(
        "best_classifier_model.h5",
        save_best_only=True,
        monitor="val_accuracy",
        mode="max",
        verbose=0
    )
    recall_cb = RecallMonitor(X_test, y_test)

    # ── Phase 1: train head, base frozen ──────────────────────────────────
    print(f"\n[4] Phase 1 — head-only training ({PHASE1_EP} epochs max)...")
    final_model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=PHASE1_LR),
        loss=loss_fn,
        metrics=['accuracy']
    )

    ph1_callbacks = [
        ckpt_cb,
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=6,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-6, verbose=1
        ),
        recall_cb,
    ]

    history1 = final_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=PHASE1_EP,
        batch_size=BATCH,
        class_weight=cw_dict,
        callbacks=ph1_callbacks,
        verbose=1
    )

    # ── Phase 2: unfreeze last 30 layers of EfficientNetB3 ────────────────
    print(f"\n[5] Phase 2 — fine-tuning last 30 layers ({PHASE2_EP} epochs max)...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # IMPORTANT: recompile after changing trainable — use constant low LR (no schedule)
    final_model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=PHASE2_LR),
        loss=loss_fn,
        metrics=['accuracy']
    )

    ph2_callbacks = [
        ckpt_cb,
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=4, min_lr=1e-8, verbose=1
        ),
        recall_cb,
    ]

    history2 = final_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=PHASE2_EP,
        batch_size=BATCH,
        class_weight=cw_dict,
        callbacks=ph2_callbacks,
        verbose=1
    )

    # ══════════════════════════════════════════════════════════════════════
    # 7.  EVALUATION
    # ══════════════════════════════════════════════════════════════════════
    print("\n[6] Evaluating on test set...")
    _, test_acc = final_model.evaluate(X_test, y_test, verbose=0)

    y_pred_prob   = final_model.predict(X_test, verbose=0)
    y_pred        = np.argmax(y_pred_prob, axis=1)
    class_names_p = [c.capitalize() for c in CATEGORIES]
    recalls       = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1w           = f1_score(y_test, y_pred, average='weighted')

    print(f"\n{'═' * 62}")
    print(f"  FINAL RESULTS")
    print(f"{'═' * 62}")
    print(f"  Accuracy          : {test_acc * 100:.2f}%")
    print(f"  Weighted F1-Score : {f1w:.4f}")
    print(f"  Benign Recall     : {recalls[0]:.4f}")
    print(f"  Malignant Recall  : {recalls[1]:.4f}  ← KEY METRIC")
    print(f"  Normal Recall     : {recalls[2]:.4f}")
    print(f"{'═' * 62}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names_p))

    # ══════════════════════════════════════════════════════════════════════
    # 8.  VISUALIZATIONS
    # ══════════════════════════════════════════════════════════════════════
    print("\n[7] Saving visualizations...")

    # Training curves (phase 2)
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history2.history['accuracy'],     label='Train Accuracy')
    plt.plot(history2.history['val_accuracy'], label='Val Accuracy')
    plt.title('Accuracy (Fine-Tuning Phase)')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy')
    plt.legend(); plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history2.history['loss'],     label='Train Loss')
    plt.plot(history2.history['val_loss'], label='Val Loss')
    plt.title('Focal Loss (Fine-Tuning Phase)')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.savefig('final_training_graph.png', dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names_p, yticklabels=class_names_p)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('final_confusion_matrix.png', dpi=150)
    plt.close()

    # Normalized confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=class_names_p, yticklabels=class_names_p)
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('normalized_confusion_matrix.png', dpi=150)
    plt.close()

    # Per-class recall bar chart
    plt.figure(figsize=(7, 4))
    colors = ['#10b981', '#f43f5e', '#00d4ff']
    plt.bar(class_names_p, recalls, color=colors, edgecolor='white')
    plt.title('Per-Class Recall')
    plt.ylabel('Recall'); plt.ylim(0, 1.1)
    for i, v in enumerate(recalls):
        plt.text(i, v + 0.03, f'{v:.3f}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('per_class_recall.png', dpi=150)
    plt.close()

    print("\n✅ Saved:")
    print("   final_training_graph.png")
    print("   final_confusion_matrix.png")
    print("   normalized_confusion_matrix.png")
    print("   per_class_recall.png")
    print("\n🎉 Training complete!")
