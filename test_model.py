import numpy as np
import tensorflow as tf

MODEL_PATH = "model.h5"

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

model = tf.keras.models.load_model(MODEL_PATH)

# Random test image: 48x48 grayscale
test_image = np.random.rand(1, 48, 48, 1).astype(np.float32)

predictions = model.predict(test_image, verbose=0)[0]

print("\nPrediction probabilities:")
for emotion, probability in zip(EMOTIONS, predictions):
    print(f"{emotion:10s}: {probability:.4f}")

print("\nProbability sum:", predictions.sum())

index = np.argmax(predictions)

print("Predicted emotion:", EMOTIONS[index])
print("Confidence:", f"{predictions[index] * 100:.2f}%")