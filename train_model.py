"""
Pneumonia Detection from Chest X-rays
Training Script — Transfer Learning with MobileNetV2

Dataset: "Chest X-Ray Images (Pneumonia)" from Kaggle
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Folder structure expected:
chest_xray/
    train/
        NORMAL/
        PNEUMONIA/
    val/
        NORMAL/
        PNEUMONIA/
    test/
        NORMAL/
        PNEUMONIA/

Run this in VS Code, Jupyter, or Google Colab.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix


# ----------------------------------------------------------------------
# STEP 1 — CONFIG
# ----------------------------------------------------------------------

DATASET_DIR = "chest_xray"          # change this if your folder is elsewhere
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_SAVE_PATH = "pneumonia_detector.h5"


# ----------------------------------------------------------------------
# STEP 2 — EXPLORE THE DATA
# ----------------------------------------------------------------------

train_dir = os.path.join(DATASET_DIR, "train")
val_dir = os.path.join(DATASET_DIR, "val")
test_dir = os.path.join(DATASET_DIR, "test")

print("Train NORMAL:", len(os.listdir(os.path.join(train_dir, "NORMAL"))))
print("Train PNEUMONIA:", len(os.listdir(os.path.join(train_dir, "PNEUMONIA"))))
print("Val NORMAL:", len(os.listdir(os.path.join(val_dir, "NORMAL"))))
print("Val PNEUMONIA:", len(os.listdir(os.path.join(val_dir, "PNEUMONIA"))))
print("Test NORMAL:", len(os.listdir(os.path.join(test_dir, "NORMAL"))))
print("Test PNEUMONIA:", len(os.listdir(os.path.join(test_dir, "PNEUMONIA"))))


# ----------------------------------------------------------------------
# STEP 3 — PREPROCESS THE IMAGES
# ----------------------------------------------------------------------

# Training data — with augmentation to help the model generalize
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Validation & test data — only normalize, no augmentation
val_test_datagen = ImageDataGenerator(rescale=1. / 255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

val_data = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_data = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False               # important — keeps labels aligned for evaluation
)

print("\nClass indices:", train_data.class_indices)   # {'NORMAL': 0, 'PNEUMONIA': 1}


# ----------------------------------------------------------------------
# STEP 4 — BUILD THE MODEL (TRANSFER LEARNING WITH MobileNetV2)
# ----------------------------------------------------------------------

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False   # freeze the pre-trained layers

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ----------------------------------------------------------------------
# STEP 5 — TRAIN THE MODEL
# ----------------------------------------------------------------------

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)


# ----------------------------------------------------------------------
# STEP 6 — EVALUATE THE MODEL
# ----------------------------------------------------------------------

# --- Accuracy & Loss curves ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"], label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()

# --- Predictions on the test set ---
y_pred_probs = model.predict(test_data)
y_pred = (y_pred_probs > 0.5).astype(int).flatten()
y_true = test_data.classes

# --- Confusion matrix ---
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Normal", "Pneumonia"],
    yticklabels=["Normal", "Pneumonia"]
)
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.savefig("confusion_matrix.png")
plt.show()

# --- Full classification report ---
report = classification_report(y_true, y_pred, target_names=["Normal", "Pneumonia"])
print(report)

with open("classification_report.txt", "w") as f:
    f.write(report)


# ----------------------------------------------------------------------
# STEP 7 — SAVE THE MODEL
# ----------------------------------------------------------------------

model.save(MODEL_SAVE_PATH)
print(f"\n✅ Model saved as {MODEL_SAVE_PATH}")
