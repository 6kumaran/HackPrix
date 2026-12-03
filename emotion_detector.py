"""
HackPrix Emotion Detector
-------------------------
Thin adapter around VisageCNN's HybridInference engine.

This file intentionally does not duplicate the VisageCNN model,
preprocessing, MediaPipe, or temporal-smoothing implementation.
"""

from pathlib import Path
import sys


# ------------------------------------------------------------------
# Locate VisageCNN
# ------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
VISAGECNN_ROOT = PROJECT_ROOT / "visagecnn"

if str(VISAGECNN_ROOT) not in sys.path:
    sys.path.insert(0, str(VISAGECNN_ROOT))


# ------------------------------------------------------------------
# Import official VisageCNN inference engine
# ------------------------------------------------------------------

from inference.run_hybrid import HybridInference


class EmotionDetector:
    """
    HackPrix-facing emotion detector.

    The underlying VisageCNN HybridInference object handles:
        - MediaPipe FaceMesh
        - 478 facial landmarks
        - face cropping
        - coordinate scaling
        - HybridEmotionNet
        - temporal smoothing
    """

    def __init__(self):
        model_path = (
            VISAGECNN_ROOT
            / "models"
            / "weights"
            / "hybrid_best_model.pth"
        )

        scaler_path = (
            VISAGECNN_ROOT
            / "models"
            / "scalers"
            / "hybrid_coordinate_scaler.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"VisageCNN model not found:\n{model_path}"
            )

        if not scaler_path.exists():
            raise FileNotFoundError(
                f"VisageCNN scaler not found:\n{scaler_path}"
            )

        self.engine = HybridInference(
            model_path=str(model_path)
        )

    def predict(self, frame):
        """
        Predict emotion from one BGR OpenCV frame.

        Returns the original VisageCNN result dictionary.
        """

        return self.engine.infer(frame)

    def predict_simple(self, frame):
        """
        Return a simplified result suitable for HackPrix UI/API code.
        """

        result = self.engine.infer(frame)

        if result["emotion"] is None:
            return {
                "emotion": None,
                "confidence": None,
                "probabilities": {},
                "face_detected": False,
            }

        emotion_classes = [
            "angry",
            "disgust",
            "fear",
            "happy",
            "neutral",
            "sad",
            "surprise",
        ]

        probabilities = {
            emotion: float(prob)
            for emotion, prob in zip(
                emotion_classes,
                result["probs"]
            )
        }

        return {
            "emotion": result["emotion"],
            "confidence": float(result["confidence"]),
            "probabilities": probabilities,
            "face_detected": True,
        }

    def close(self):
        """
        Release MediaPipe resources.
        """

        if hasattr(self.engine, "face_mesh"):
            self.engine.face_mesh.close()