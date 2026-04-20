import os, random, cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from preprocessing_utils import remove_yellow_artifacts
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, recall_score

np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

CATEGORIES = ['benign', 'malignant']

def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def load_data(path, size=(300, 300)):
    X, y = [], []
    for i, cat in enumerate(CATEGORIES):
        folder = os.path.join(path, cat)
        if not os.path.exists(folder):
            continue
        for f in os.listdir(folder):
            if not f.endswith(".png") or "_mask" in f:
                continue
            img_path = os.path.join(folder, f)
            mask_path = img_path.replace(".png", "_mask.png")
            img = cv2.imread(img_path)
            if img is None:
                continue
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, 0)
                if mask is not None:
                    coords = cv2.findNonZero(mask)
                    if coords is not None:
                        x_box, y_box, w_box, h_box = cv2.boundingRect(coords)
                        if w_box > 5 and h_box > 5:
                            img = img[y_box:y_box+h_box, x_box:x_box+w_box]
            img = remove_yellow_artifacts(img)
            img = apply_clahe(img)
            img = cv2.GaussianBlur(img, (0,0), 1)
            img = cv2.addWeighted(img, 1.5, img, -0.5, 0)
            img = cv2.resize(img, size)
            X.append(img)
            y.append(i)
    return np.array(X, dtype=np.uint8), np.array(y)

def build_model():
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(300, 300, 3)
    )
    base.trainable = False
    inp = layers.Input((300, 300, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(2, activation='softmax')(x)
    return keras.Model(inp, out), base

def build_aug():
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.25),
        layers.RandomContrast(0.3),
    ])

def weighted_loss():
    weights = tf.constant([1.0, 3.5])
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        w = tf.gather(weights, y_true)
        return ce * w
    return loss

def get_callbacks():
    return [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=5,
            verbose=1
        )
    ]

if __name__ == "__main__":
    X, y = load_data("Dataset_BUSI_with_GT")
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    model, base = build_model()
    aug = build_aug()
    inp = layers.Input((300, 300, 3))
    x = aug(inp)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    out = model(x)
    model_final = keras.Model(inp, out)
    model_final.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss=weighted_loss(),
        metrics=["accuracy"]
    )
    model_final.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=15,
        batch_size=8,
        callbacks=get_callbacks()
    )
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    model_final.compile(
        optimizer=keras.optimizers.Adam(3e-5),
        loss=weighted_loss(),
        metrics=["accuracy"]
    )
    model_final.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=45,
        batch_size=8,
        callbacks=get_callbacks()
    )
    _, acc = model_final.evaluate(X_test, y_test, verbose=0)
    preds = np.argmax(model_final.predict(X_test), axis=1)
    recalls = recall_score(y_test, preds, average=None)
    print("\nAccuracy:", acc)
    print("Recall:", recalls)
    print(classification_report(y_test, preds, target_names=CATEGORIES))
    model_final.save("best_classifier_model.h5")
