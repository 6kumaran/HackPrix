import cv2
from emotion_detector import EmotionDetector


detector = EmotionDetector()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Webcam started.")
print("Press Q to quit.\n")

frame_count = 0

try:
    while True:
        ok, frame = camera.read()

        if not ok:
            print("Failed to read webcam frame.")
            break

        frame_count += 1

        # Run inference every 3rd frame to reduce CPU load.
        if frame_count % 3 == 0:

            result = detector.predict_simple(frame)

            if result["face_detected"]:
                emotion = result["emotion"]
                confidence = result["confidence"]

                print(
                    f"[Frame {frame_count:05d}] "
                    f"{emotion.upper():8s} "
                    f"{confidence * 100:5.1f}%"
                )
            else:
                print(
                    f"[Frame {frame_count:05d}] "
                    "No face detected"
                )

        cv2.imshow("HackPrix - Emotion Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\nWebcam stopped.")