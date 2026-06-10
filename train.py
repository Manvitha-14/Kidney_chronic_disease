import os
from collections import Counter

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
print("Importing TensorFlow... please wait.", flush=True)
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


IMAGE_SIZE = (224, 224)
DATASET_PATH = "dataset"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42
CLASS_NAMES = ["HC", "Disease"]
ACCURACY_GRAPH_PATH = "accuracy_graph.png"
LOSS_GRAPH_PATH = "loss_graph.png"


# -------------------------------
# LOAD ONE SLICE
# -------------------------------
def load_nifti_slice(path):
    img = nib.load(path)
    data = img.get_fdata()

    slice_img = data[:, :, data.shape[2] // 2]

    slice_img = slice_img - np.min(slice_img)
    max_value = np.max(slice_img)
    if max_value != 0:
        slice_img = slice_img / max_value

    slice_img = (slice_img * 255).astype(np.uint8)
    slice_img = cv2.resize(slice_img, IMAGE_SIZE)

    return slice_img


def load_dataset(dataset_path):
    X, y = [], []

    print("\nLoading dataset...\n")

    for label, folder in enumerate(CLASS_NAMES):
        path = os.path.join(dataset_path, folder)
        files = os.listdir(path)
        print(f"{folder}: {len(files)} files")

        for file_name in files:
            if file_name.endswith(".nii.gz") and "mask" not in file_name:
                img = load_nifti_slice(os.path.join(path, file_name))
                X.append(img)
                y.append(label)

    print("\nTotal samples:", len(X))
    print("Class distribution:", Counter(y))

    X = np.array(X, dtype=np.float32).reshape(-1, 224, 224, 1) / 255.0
    y = np.array(y)
    return X, y


def split_count(total, ratio):
    return int(round(total * ratio))


def stratified_split_indices(y):
    if not np.isclose(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0):
        raise ValueError("TRAIN_RATIO, VAL_RATIO, and TEST_RATIO must sum to 1.0")

    rng = np.random.default_rng(RANDOM_STATE)
    train_indices, val_indices, test_indices = [], [], []

    for class_id in np.unique(y):
        class_indices = np.where(y == class_id)[0]
        shuffled = rng.permutation(class_indices)
        total = len(shuffled)

        train_count = split_count(total, TRAIN_RATIO)
        val_count = split_count(total, VAL_RATIO)
        test_count = total - train_count - val_count

        train_indices.extend(shuffled[:train_count])
        val_indices.extend(shuffled[train_count : train_count + val_count])
        test_indices.extend(shuffled[train_count + val_count :])

    return (
        rng.permutation(np.array(train_indices)),
        rng.permutation(np.array(val_indices)),
        rng.permutation(np.array(test_indices)),
    )


def split_dataset(X, y):
    train_idx, val_idx, test_idx = stratified_split_indices(y)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(
        f"Dataset split -> train: {len(X_train)}, "
        f"validation: {len(X_val)}, test: {len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_balanced_class_weights(y_train):
    class_weights = {}
    total = len(y_train)
    classes = np.unique(y_train)

    for class_id in classes:
        count = np.sum(y_train == class_id)
        class_weights[int(class_id)] = total / (len(classes) * count)

    return class_weights


def confusion_matrix_binary(y_true, y_pred):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def print_classification_report(y_true, y_pred):
    print("\nClassification Report:")
    print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Support':>10}")

    for class_id, class_name in enumerate(CLASS_NAMES):
        tp = np.sum((y_true == class_id) & (y_pred == class_id))
        fp = np.sum((y_true != class_id) & (y_pred == class_id))
        fn = np.sum((y_true == class_id) & (y_pred != class_id))
        support = np.sum(y_true == class_id)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        print(
            f"{class_name:<10} "
            f"{precision:>10.4f} "
            f"{recall:>10.4f} "
            f"{f1_score:>10.4f} "
            f"{int(support):>10}"
        )


def build_model():
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 1)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_graphs(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], label="Train Accuracy", marker="o")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation Accuracy", marker="o")
    plt.title("Accuracy vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ACCURACY_GRAPH_PATH, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], label="Train Loss", marker="o")
    plt.plot(epochs, history.history["val_loss"], label="Validation Loss", marker="o")
    plt.title("Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_GRAPH_PATH, dpi=200)
    plt.close()

    print(f"Saved epoch graphs: {ACCURACY_GRAPH_PATH}, {LOSS_GRAPH_PATH}")


X, y = load_dataset(DATASET_PATH)
X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)

class_weights = compute_balanced_class_weights(y_train)
print("Class weights:", class_weights)

model = build_model()
model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=8,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
)

save_training_graphs(history)

loss, acc = model.evaluate(X_test, y_test)
print("\nTest accuracy:", acc)

y_pred = (model.predict(X_test) > 0.5).astype("int32").reshape(-1)

print_classification_report(y_test, y_pred)
print("\nConfusion Matrix:")
print(confusion_matrix_binary(y_test, y_pred))

model.save("model.keras")
print("Model saved!")
"""

# -------------------------------
# LOAD DATASET
# -------------------------------
X, y = [], []
dataset_path = "dataset"

print("\n📂 Loading dataset...\n")

for label, folder in enumerate(["HC", "Disease"]):
    path = os.path.join(dataset_path, folder)

    files = os.listdir(path)
    print(f"{folder}: {len(files)} files")

    for file in files:
        if file.endswith(".nii.gz") and "mask" not in file:
            img = load_nifti_slice(os.path.join(path, file))
            X.append(img)
            y.append(label)

print("\nTotal samples:", len(X))
print("Class distribution:", Counter(y))


# -------------------------------
# PREPROCESS
# -------------------------------
X = np.array(X).reshape(-1, 224, 224, 1) / 255.0
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# -------------------------------
# 🔥 CLASS WEIGHTS (IMPORTANT FIX)
# -------------------------------
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)


# -------------------------------
# MODEL
# -------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


# -------------------------------
# TRAIN
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=8,
    validation_data=(X_test, y_test),
    class_weight=class_weights   # 🔥 FIX
)


# -------------------------------
# EVALUATE
# -------------------------------
loss, acc = model.evaluate(X_test, y_test)
print("\nAccuracy:", acc)

y_pred = (model.predict(X_test) > 0.5).astype("int32")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# -------------------------------
# SAVE MODEL
# -------------------------------
model.save("model.keras")
print("Model saved!")
"""
