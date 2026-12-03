"""
HackPrix - Facial Emotion Detection
-----------------------------------
Uses VisageCNN HybridEmotionNet instead of the old model.h5 pipeline.

The old Haar Cascade + TensorFlow model has been retired from the
active application pipeline but model.h5 is intentionally kept in
the repository as a backup/reference.
"""

import cv2
import pandas as pd

from emotion_detector import EmotionDetector


# ============================================================
# Emotion Detector
# ============================================================

_detector = None


def get_detector():
    """
    Create the VisageCNN detector once and reuse it.

    Loading the model for every frame would be extremely expensive,
    so the detector is kept as a singleton.
    """
    global _detector

    if _detector is None:
        _detector = EmotionDetector()

    return _detector


def detect_emotions(frame):
    """
    Detect the user's facial emotion from an OpenCV BGR frame.

    Returns:
        frame, predicted_emotion
    """

    detector = get_detector()

    raw_result = detector.predict(frame)

    predicted_emotion = raw_result["emotion"]

    if predicted_emotion is None:
        return frame, ""

    predicted_emotion = predicted_emotion.capitalize()

    if raw_result["bbox"] is not None:
        x1, y1, x2, y2 = raw_result["bbox"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        confidence = raw_result["confidence"]

        label = (
            f"{predicted_emotion} "
            f"{confidence * 100:.1f}%"
        )

        cv2.putText(
            frame,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (36, 255, 12),
            2
        )

    return frame, predicted_emotion


# ============================================================
# Music Data
# ============================================================

Music_Player = pd.read_csv("data_moods.csv")

Music_Player = Music_Player[
    ["name", "artist", "mood", "popularity"]
]


# ============================================================
# Music Recommendation
# ============================================================

def Recommend_Songs(pred_class):
    """
    Recommend five popular songs based on detected emotion.

    This preserves the original HackPrix recommendation mapping
    for now. We will improve the mapping later.
    """

    if pred_class == "Disgust":
        Play = Music_Player[
            Music_Player["mood"] == "Sad"
        ]

    elif pred_class in ("Happy", "Sad"):
        Play = Music_Player[
            Music_Player["mood"] == "Happy"
        ]

    elif pred_class in ("Fear", "Angry"):
        Play = Music_Player[
            Music_Player["mood"] == "Calm"
        ]

    elif pred_class in ("Surprise", "Neutral"):
        Play = Music_Player[
            Music_Player["mood"] == "Energetic"
        ]

    else:
        Play = Music_Player

    Play = (
        Play
        .sort_values(by="popularity", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    return Play


# ============================================================
# Cleanup
# ============================================================

def close_detector():
    """
    Release MediaPipe resources when the application exits.
    """

    global _detector

    if _detector is not None:
        _detector.close()
        _detector = None


# ============================================================
# Standalone Test
# ============================================================

def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("HackPrix Emotion Detection")
    print("VisageCNN HybridEmotionNet active.")
    print("Press Q to quit.\n")

    last_emotion = ""

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame, emotion = detect_emotions(frame)

            if emotion and emotion != last_emotion:
                print(f"Detected emotion: {emotion}")
                last_emotion = emotion

            cv2.imshow(
                "HackPrix - Emotion Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        close_detector()


if __name__ == "__main__":
    main()