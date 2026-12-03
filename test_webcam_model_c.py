import cv2
import numpy as np
import tensorflow as tf


MODEL_PATH = r"emotion_model_output_model_c\emotion_model_c_best.keras"

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]


print("Loading Model C...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model C loaded.")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# ------------------------------------------------------------
# OpenCV Haar Cascade
# ------------------------------------------------------------

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError(
        f"Could not load Haar cascade:\n{cascade_path}"
    )


# ------------------------------------------------------------
# Webcam
# ------------------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")


print("\nWebcam started.")
print("Press Q to quit.")


frame_count = 0
log_every = 10
while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize exactly like training
        face = cv2.resize(
            face,
            (48, 48)
        )

        # Normalize
        face = face.astype("float32") / 255.0

        # Shape:
        # (48,48)
        #     ↓
        # (48,48,1)
        #     ↓
        # (1,48,48,1)

        face = np.expand_dims(
            face,
            axis=-1
        )

        face = np.expand_dims(
            face,
            axis=0
        )

        # Prediction
        probabilities = model.predict(
            face,
            verbose=0
        )[0]
        frame_count += 1

        if frame_count % log_every == 0:

            top_indices = np.argsort(probabilities)[-3:][::-1]

            top_predictions = []

            for index in top_indices:
                top_predictions.append(
                    f"{EMOTIONS[index]}={probabilities[index] * 100:.1f}%"
                )

            print(
                f"[Frame {frame_count:05d}] "
                + " | ".join(top_predictions)
            )

        emotion_index = np.argmax(
            probabilities
        )

        emotion = EMOTIONS[emotion_index]

        confidence = probabilities[emotion_index] * 100

        # ----------------------------------------------------
        # Draw face rectangle
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Display prediction
        # ----------------------------------------------------

        label = f"{emotion}: {confidence:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Display top 3 probabilities
        # ----------------------------------------------------

        top_indices = np.argsort(
            probabilities
        )[-3:][::-1]

        text_y = y + h + 25

        for rank, index in enumerate(top_indices):

            text = (
                f"{EMOTIONS[index]}: "
                f"{probabilities[index] * 100:.1f}%"
            )

            cv2.putText(
                frame,
                text,
                (x, text_y + rank * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    cv2.imshow(
        "HackPrix - Model C Emotion Detection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

print("Webcam stopped.")