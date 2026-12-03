import os
import atexit
import base64
import json
import re
import threading
import cv2
import numpy as np
import requests
import time

from flask import Flask, request, jsonify, render_template

from emotion_detector import EmotionDetector
from music_recommender import recommend_songs
from therapist_service import TherapyRouteAdapter
from therapist_geolocation import geocode_therapist_locations
app = Flask(__name__)

# Therapist directory cache: profile enrichment runs once per app process.
_therapist_directory_cache = None
_therapist_directory_lock = threading.Lock()


# ============================================================
# VisageCNN Emotion Detector
# ============================================================

_detector = EmotionDetector()
_detector_lock = threading.Lock()

# ============================================================
# Real-World Music Recommendation Cache
# ============================================================

_recommendation_cache = {}

# ============================================================
# Current Detected Emotion
# ============================================================
_current_emotion = None
_current_emotion_confidence = None
_current_emotion_updated_at = None

_emotion_state_lock = threading.Lock()
def _get_latest_emotion(max_age_seconds=30):
    """
    Return the latest webcam emotion if it is recent enough.
    """

    with _emotion_state_lock:

        if (
            _current_emotion is None
            or _current_emotion_updated_at is None
        ):
            return None

        age = time.time() - _current_emotion_updated_at

        if age > max_age_seconds:
            return None

        return {
            "emotion": _current_emotion,
            "confidence": _current_emotion_confidence,
            "face_detected": True,
        }


def _run_emotion_inference(frame):
    """
    Run the existing emotion detector safely.

    HybridInference maintains temporal smoothing state, so inference
    must not be allowed to run concurrently from /emotion and /chat.
    """
    with _detector_lock:
        return _detector.predict_simple(frame)

# ============================================================
# Local Qwen3 Chatbot via Ollama
# ============================================================

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:4b-instruct"


# ============================================================
# Conversation History
# ============================================================

_SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "/no_think\n\n"
        "You are part of HackPrix, an application that includes "
"a continuously running facial emotion detection system. "

"HackPrix provides you with the latest detected facial "
"emotion and confidence whenever a recent result is available. "

"You receive this information from the application's "
"emotion detection pipeline. You do not need direct access "
"to the webcam or raw camera images. "

"NEVER claim that you cannot access HackPrix's emotion "
"detection system when emotion context is provided. "

"When asked about the user's current emotion, use the "
"latest supplied facial emotion and confidence. "

"Remember that facial emotion detection estimates facial "
"expressions and cannot establish someone's actual feelings. "

"You cannot assess the user's physical appearance, clothing, "
"or other visual characteristics because you only receive "
"emotion metadata, not the camera image. "
    )
}

# Stores the current conversation while Flask is running.
_conversation_history = []

# Maximum number of previous user/assistant messages retained.
# 10 means up to 5 previous conversation turns.
MAX_HISTORY_MESSAGES = 10


# ============================================================
# Ollama Music Recommendation Tool
# ============================================================

MUSIC_TOOL = {
    "type": "function",
    "function": {
        "name": "recommend_music",
        "description": (
            "Get real music recommendations from HackPrix for the requested "
            "emotion or mood. Use this tool whenever the user asks for song "
            "or music recommendations. Never invent song recommendations. "
            "If the user asks for music based on their current facial emotion, "
            "use the emotion supplied in the facial emotion context."
        ),
        "parameters": {
            "type": "object",
            "required": ["emotion"],
            "properties": {
                "emotion": {
                    "type": "string",
                    "description": (
                        "The emotion or mood to use for music recommendations. "
                        "Prefer one of: Happy, Sad, Angry, Fear, Disgust, "
                        "Surprise, Neutral."
                    )
                }
            }
        }
    }
}

_ALLOWED_EMOTIONS = {
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
    "neutral"
}


def _normalize_tool_emotion(emotion):
    """Validate and normalize an emotion supplied by the model."""

    if not isinstance(emotion, str):
        return None

    normalized = emotion.strip().lower()

    if normalized == "surprised":
        normalized = "surprise"

    if normalized not in _ALLOWED_EMOTIONS:
        return None

    return normalized.capitalize()


def _build_music_tool_result(emotion):
    """Run the real music recommender and return only useful song metadata."""

    normalized_emotion = _normalize_tool_emotion(emotion)

    if normalized_emotion is None:
        return {
            "success": False,
            "error": "Invalid emotion supplied to the music tool."
        }

    songs = recommend_songs(normalized_emotion, count=5)

    # Do not pass external URLs to the chatbot. The existing Recommended
    # Music UI already owns the link-bearing song cards.
    tool_songs = [
        {
            "name": song.get("name", ""),
            "artist": song.get("artist", ""),
            "album": song.get("album", ""),
            "genre": song.get("genre", "")
        }
        for song in songs
    ]

    return {
        "success": True,
        "emotion": normalized_emotion,
        "songs": tool_songs
    }
# ---------------------------------------------------------------------------
# Facial-emotion chat intent
# ---------------------------------------------------------------------------

_FACIAL_EMOTION_PATTERNS = [
    # Direct questions about the user's current emotion/mood
    re.compile(r"\bhow\s+am\s+i\s+(?:emotionally|feeling|doing)\b", re.I),
    re.compile(
        r"\bwhat(?:\s+is|'s)\s+my\s+(?:current\s+)?(?:emotion|mood)\b",
        re.I,
    ),
    re.compile(
        r"\bwhat\s+emotion\s+(?:am\s+i|do\s+i\s+show)\b",
        re.I,
    ),
    re.compile(
        r"\bwhat\s+are\s+my\s+(?:current\s+)?emotions?\b",
        re.I,
    ),
    re.compile(
        r"\b(?:tell|show)\s+me\s+my\s+(?:current\s+)?(?:emotion|mood)\b",
        re.I,
    ),

    # Explicit requests to read/detect the user's facial emotion
    re.compile(
        r"\b(?:detect|determine|read|analy[sz]e)\s+"
        r"(?:my\s+)?(?:current\s+)?(?:facial\s+)?emotion\b",
        re.I,
    ),
    re.compile(
        r"\b(?:what|which)\s+emotion\s+(?:is|does)\s+my\s+"
        r"(?:face|facial\s+expression)\s+show\b",
        re.I,
    ),
]


_FACIAL_MUSIC_PATTERNS = [
    re.compile(
        r"\b(?:suggest|recommend|give|find)\b.*"
        r"\b(?:songs?|music|playlist)\b.*"
        r"\b(?:based\s+on|for)\s+my\s+"
        r"(?:current\s+)?(?:emotion|mood|facial\s+expression)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:songs?|music|playlist)\b.*"
        r"\b(?:based\s+on|according\s+to)\s+my\s+"
        r"(?:current\s+)?(?:emotion|mood|facial\s+expression)\b",
        re.I,
    ),
]


def _detect_facial_emotion_intent(message):
    """
    Decide whether this chat request explicitly requires the user's
    current facial emotion from the camera.

    Returns:
        {
            "requires_facial_emotion": bool,
            "is_facial_music_request": bool
        }

    Generic emotional discussions intentionally do not match.
    """
    text = " ".join(message.lower().split())

    is_facial_music_request = any(
        pattern.search(text)
        for pattern in _FACIAL_MUSIC_PATTERNS
    )

    is_facial_emotion_request = any(
        pattern.search(text)
        for pattern in _FACIAL_EMOTION_PATTERNS
    )

    return {
        "requires_facial_emotion": (
            is_facial_emotion_request or is_facial_music_request
        ),
        "is_facial_music_request": is_facial_music_request,
    }

def generate_response(
    message,
    facial_emotion_result=None,
    forced_music_emotion=None,
):

    global _conversation_history
    global _current_emotion
    global _current_emotion_confidence

    # --------------------------------------------------------
    # Add the new user message
    # --------------------------------------------------------

    _conversation_history.append({
        "role": "user",
        "content": message
    })

    # --------------------------------------------------------
    # Keep only the most recent conversation messages
    # --------------------------------------------------------

    history = _conversation_history[-MAX_HISTORY_MESSAGES:]

    # --------------------------------------------------------
    # Build current emotion context
    # --------------------------------------------------------

    messages = [
        _SYSTEM_MESSAGE
    ]

    # Facial emotion is included ONLY when this specific chat request
    # explicitly required a fresh camera inference.
    # --------------------------------------------------------
    # Automatically supply the latest detected emotion
    # --------------------------------------------------------

    latest_emotion = (
        facial_emotion_result
        if facial_emotion_result is not None
        else _get_latest_emotion()
    )

    if latest_emotion is not None:

        detected_emotion = latest_emotion["emotion"]
        detected_confidence = latest_emotion["confidence"]

        emotion_context = (
            "LATEST FACIAL EMOTION CONTEXT FROM HACKPRIX:\n"
            f"Detected expression: {detected_emotion}\n"
            f"Confidence: {detected_confidence * 100:.1f}%\n\n"
            "This information comes from HackPrix's active "
            "facial emotion detection pipeline.\n"
            "You have access to this emotion metadata even "
            "though you do not receive the raw webcam image.\n"
            "Use it naturally when relevant to the user's request.\n"
            "For music recommendations, use this detected emotion "
            "unless the user explicitly specifies another mood.\n"
            "Do not unnecessarily ask the user what their mood is.\n"
            "Do not assume this expression definitively represents "
            "their actual emotional state."
        )

        messages.append({
            "role": "system",
            "content": emotion_context
        })

    # For a facial-emotion music request, the application—not Qwen—
    # determines the emotion used for the music recommendation.
    if forced_music_emotion is not None:
        messages.append({
            "role": "system",
            "content": (
                "IMPORTANT: This is a music request based on the user's "
                "current facial emotion. The application has determined "
                f"the current emotion is {forced_music_emotion}. "
                "When calling recommend_music, you MUST use exactly this "
                "emotion. Do not substitute another emotion."
            ),
        })


    messages.extend(history)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "tools": [MUSIC_TOOL],
        "stream": False,
        "think": False,

        "options": {
            "temperature": 0.7,
            "num_predict": 400
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()
        assistant_message = result.get("message", {})
        tool_calls = assistant_message.get("tool_calls", [])

        # ----------------------------------------------------
        # Execute one controlled music tool call, if requested
        # ----------------------------------------------------

        if tool_calls:

            tool_call = tool_calls[0]
            function = tool_call.get("function", {})
            tool_name = function.get("name")
            arguments = function.get("arguments", {})

            if tool_name != "recommend_music":
                raise ValueError(
                    f"Unsupported Ollama tool call: {tool_name!r}"
                )

            if not isinstance(arguments, dict):
                raise ValueError(
                    "Invalid arguments returned for recommend_music."
                )

            tool_emotion = (
                forced_music_emotion
                if forced_music_emotion is not None
                else arguments.get("emotion")
            )

            tool_result = _build_music_tool_result(tool_emotion)

            # Give Ollama the assistant tool-call message followed by the
            # actual result produced by HackPrix's music recommender.
            messages.append(assistant_message)
            messages.append({
                "role": "tool",
                "content": json.dumps(
                    tool_result,
                    ensure_ascii=False
                )
            })

            # Do not send tools on this second request. This keeps the first
            # integration intentionally single-step instead of creating an
            # unrestricted agent loop.
            follow_up_payload = {
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "think": False,

                "options": {
                    "temperature": 0.7,
                    "num_predict": 400
                }
            }

            follow_up_response = requests.post(
                OLLAMA_URL,
                json=follow_up_payload,
                timeout=120
            )

            follow_up_response.raise_for_status()
            result = follow_up_response.json()

        content = result.get(
            "message",
            {}
        ).get(
            "content",
            ""
        )

        # ----------------------------------------------------
        # Remove Qwen thinking/reasoning if present
        # ----------------------------------------------------

        if "<think>" in content and "</think>" in content:

            content = content.split("</think>", 1)[1]

        elif "</think>" in content:

            content = content.split("</think>", 1)[1]

        content = content.strip()

        # ----------------------------------------------------
        # Store the assistant response in conversation history
        # ----------------------------------------------------

        _conversation_history.append({
            "role": "assistant",
            "content": content
        })

        # ----------------------------------------------------
        # Trim history after adding assistant response
        # ----------------------------------------------------

        _conversation_history = _conversation_history[
            -MAX_HISTORY_MESSAGES:
        ]

        return content

    except requests.exceptions.RequestException as e:

        # Remove the user message if the Ollama request failed.
        if _conversation_history and \
           _conversation_history[-1]["role"] == "user":

            _conversation_history.pop()

        print(
            "Ollama connection error:",
            repr(e)
        )

        return "Sorry, I couldn't connect to the local AI model."

    except Exception as e:

        # Remove the user message if processing failed.
        if _conversation_history and \
           _conversation_history[-1]["role"] == "user":

            _conversation_history.pop()

        print(
            "Chatbot error:",
            repr(e)
        )

        return "Sorry, I couldn't process your message."


# ============================================================
# Routes
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/therapists")
def therapists():
    """Render the therapist directory using source-derived profile data."""
    global _therapist_directory_cache

    directory_error = None

    if _therapist_directory_cache is None:
        with _therapist_directory_lock:
            # Recheck after acquiring the lock to avoid duplicate scraping.
            if _therapist_directory_cache is None:
                try:
                    adapter = TherapyRouteAdapter()
                    _therapist_directory_cache = adapter.get_therapists(
                        enrich_profiles=True,
                        delay=0.5,
                    )
                except requests.RequestException as exc:
                    print(f"[Therapists] TherapyRoute fetch failed: {exc}")
                    directory_error = (
                        "The therapist directory is temporarily unavailable. "
                        "Please try again later."
                    )
                    _therapist_directory_cache = []

    therapists_data = _therapist_directory_cache or []
    return render_template(
        "therapists.html",
        therapists=therapists_data,
        directory_error=directory_error,
    )


@app.route("/api/therapists/locations", methods=["GET"])
def therapist_locations():
    global _therapist_directory_cache

    # Reuse the therapist directory already fetched by /therapists.
    if _therapist_directory_cache is None:
        with _therapist_directory_lock:
            if _therapist_directory_cache is None:
                try:
                    adapter = TherapyRouteAdapter()
                    _therapist_directory_cache = adapter.get_therapists(
                        enrich_profiles=True,
                        delay=0.5,
                    )
                except Exception:
                    app.logger.exception(
                        "Could not load therapist directory for geolocation"
                    )
                    return jsonify({
                        "locations": [],
                        "error": "Therapist directory is temporarily unavailable."
                    }), 503

    try:
        locations = geocode_therapist_locations(
            _therapist_directory_cache or []
        )
    except Exception:
        app.logger.exception("Therapist provider geocoding failed")
        return jsonify({
            "locations": [],
            "error": "Provider locations could not be resolved right now."
        }), 503

    response = jsonify({
        "locations": locations,
        "attribution": "© OpenStreetMap contributors"
    })
    response.headers["Cache-Control"] = "no-store"

    return response




@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({
            "response": "Please enter a message."
        }), 400

    intent = _detect_facial_emotion_intent(user_message)

    facial_emotion_result = None
    forced_music_emotion = None

    # ---------------------------------------------------------------
    # Reuse the latest emotion detected by the webcam pipeline.
    # No additional camera frame is required.
    # ---------------------------------------------------------------

    if intent["requires_facial_emotion"]:

        facial_emotion_result = _get_latest_emotion()

        if facial_emotion_result is None:
            return jsonify({
                "response": (
                    "I don't have a recent facial emotion result. "
                    "Please make sure your webcam and emotion "
                    "detection are running."
                )
            }), 200

        # Use the detected emotion for facial-emotion music requests.
        if intent["is_facial_music_request"]:

            forced_music_emotion = (
                facial_emotion_result["emotion"]
            )

    # ---------------------------------------------------------------
    # Generate chatbot response
    # ---------------------------------------------------------------

    response = generate_response(
        user_message,
        facial_emotion_result=facial_emotion_result,
        forced_music_emotion=forced_music_emotion
    )

    # ---------------------------------------------------------------
    # ALWAYS return a valid Flask response
    # ---------------------------------------------------------------

    return jsonify({
        "response": response
    })



# ============================================================
# Emotion Detection API
# ============================================================

@app.route("/emotion", methods=["POST"])
def emotion():
    global _current_emotion_updated_at
    global _current_emotion
    global _current_emotion_confidence

    try:

        data = request.get_json(silent=True) or {}

        image_data = data.get("image")

        if not image_data:
            return jsonify({
                "success": False,
                "error": "No image supplied."
            }), 400

        # Remove data URL prefix if present
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        # Base64 → bytes
        image_bytes = base64.b64decode(image_data)

        # Bytes → NumPy array
        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        # NumPy array → OpenCV BGR image
        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "success": False,
                "error": "Could not decode image."
            }), 400

        # ----------------------------------------------------
        # VisageCNN inference
        # ----------------------------------------------------

        result = _run_emotion_inference(frame)

        if not result["face_detected"]:

            with _emotion_state_lock:
                _current_emotion = None
                _current_emotion_confidence = None
                _current_emotion_updated_at = None

            return jsonify({
                "success": True,
                "face_detected": False,
                "emotion": None,
                "confidence": None,
                "probabilities": {},
                "songs": []
            })

        emotion = result["emotion"].capitalize()

        with _emotion_state_lock:
            _current_emotion = emotion
            _current_emotion_confidence = result["confidence"]
            _current_emotion_updated_at = time.time()

        # ------------------------------------------------------------
        # Real-world music recommendations
        # ------------------------------------------------------------
        # Only query the external music catalog once per emotion.
        # Repeated webcam frames reuse the cached recommendations.

        if emotion not in _recommendation_cache:

            print(
                f"[Music] Fetching recommendations for: {emotion}"
            )

            _recommendation_cache[emotion] = recommend_songs(
                emotion,
                count=5
            )


        songs = _recommendation_cache[emotion]

        return jsonify({
            "success": True,
            "face_detected": True,
            "emotion": emotion,
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "songs": songs
        })

    except Exception as e:

        print("Emotion API error:", repr(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ============================================================
# Cleanup
# ============================================================

@atexit.register
def cleanup():

    global _detector

    try:
        if _detector is not None:
            _detector.close()
    except Exception:
        pass


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)