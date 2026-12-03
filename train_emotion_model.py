import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    Activation,
    MaxPooling2D,
    Dropout,
    GlobalAveragePooling2D,
    Dense,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
)
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = r"C:\Users\KUMARAN\Downloads\archive\images"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")

OUTPUT_DIR = "emotion_model_output_model_c"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "emotion_model_c_best.keras"
)

IMG_SIZE = (48, 48)
BATCH_SIZE = 128
EPOCHS = 50

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]


# ============================================================
# ENVIRONMENT
# ============================================================

print("=" * 60)
print("HackPrix - Facial Emotion Model C")
print("=" * 60)

print("\nTensorFlow:", tf.__version__)
print("Training:", TRAIN_DIR)
print("Validation:", VAL_DIR)

print("\nDevices:")
print(tf.config.list_physical_devices())


# ============================================================
# DATA
# ============================================================

print("\nCreating data generators...")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)


train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=True,
    classes=CLASS_NAMES,
    seed=42,
)

validation_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False,
    classes=CLASS_NAMES,
)


print("\nClass indices:")
print(train_generator.class_indices)

print("\nTraining samples:", train_generator.samples)
print("Validation samples:", validation_generator.samples)


# ============================================================
# SOFTENED CLASS WEIGHTS
# ============================================================

print("\nCalculating softened class weights...")

class_counts = np.bincount(
    train_generator.classes,
    minlength=len(CLASS_NAMES)
)

# Standard balanced weights are:
# total_samples / (number_of_classes * class_count)
#
# However, the rare Disgust class produces a very large weight.
# We soften the weighting using sqrt() so that rare classes
# receive more attention without dominating training.

total_samples = len(train_generator.classes)
num_classes = len(CLASS_NAMES)

balanced_weights = (
    total_samples /
    (num_classes * class_counts)
)

soft_weights = np.sqrt(balanced_weights)

# Normalize weights around 1.0
soft_weights = soft_weights / np.mean(soft_weights)

# Safety cap
soft_weights = np.clip(
    soft_weights,
    0.70,
    3.00
)

class_weights = {
    i: float(soft_weights[i])
    for i in range(num_classes)
}

print("\nClass distribution and weights:")

for i, name in enumerate(CLASS_NAMES):
    print(
        f"{name:10s}: "
        f"{class_counts[i]:5d} images  "
        f"weight={class_weights[i]:.4f}"
    )


# ============================================================
# MODEL C
# ============================================================

print("\nBuilding Model C...")

model = Sequential([
    Input(shape=(48, 48, 1)),

    # Block 1
    Conv2D(64, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    Conv2D(64, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Block 2
    Conv2D(128, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    Conv2D(128, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Block 3
    Conv2D(256, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    Conv2D(256, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.30),

    # Block 4
    Conv2D(256, (3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.30),

    # Instead of Flatten -> huge Dense layers
    GlobalAveragePooling2D(),

    Dense(256),
    BatchNormalization(),
    Activation("relu"),
    Dropout(0.40),

    Dense(
        len(CLASS_NAMES),
        activation="softmax"
    ),
])


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


print("\nModel summary:")
model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1,
)

early_stopping = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=8,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1,
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 60)
print("STARTING MODEL C TRAINING")
print("=" * 60)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
    ],
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.json"
)

with open(history_path, "w") as f:
    json.dump(
        {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        },
        f,
        indent=2,
    )


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best Model C...")

best_model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# VALIDATION
# ============================================================

print("\nGenerating validation predictions...")

validation_generator.reset()

probabilities = best_model.predict(
    validation_generator,
    verbose=1
)

predicted_classes = np.argmax(
    probabilities,
    axis=1
)

true_classes = validation_generator.classes


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_classes,
    predicted_classes
)

print("\n" + "=" * 60)
print("MODEL C - CONFUSION MATRIX")
print("=" * 60)

print("\nRows = Actual")
print("Columns = Predicted\n")

print(
    "             " +
    " ".join(
        f"{name[:5]:>6}"
        for name in CLASS_NAMES
    )
)

for i, name in enumerate(CLASS_NAMES):
    print(
        f"{name[:10]:>10} " +
        " ".join(
            f"{value:6d}"
            for value in cm[i]
        )
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    true_classes,
    predicted_classes,
    target_names=CLASS_NAMES,
    digits=4,
)

print("\n" + "=" * 60)
print("MODEL C - CLASSIFICATION REPORT")
print("=" * 60)

print(report)

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_report.txt"
)

with open(report_path, "w") as f:
    f.write(report)


# ============================================================
# FINAL EVALUATION
# ============================================================

loss, accuracy = best_model.evaluate(
    validation_generator,
    verbose=1
)

print("\n" + "=" * 60)
print("MODEL C - FINAL RESULT")
print("=" * 60)

print(f"Validation loss:     {loss:.4f}")
print(f"Validation accuracy: {accuracy:.4%}")

print("\nBest Model C:")
print(MODEL_PATH)

print("\nTraining complete.")