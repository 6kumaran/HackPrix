import os
import atexit
import base64
import binascii
import json
import re
import threading
import cv2
import numpy as np
import requests
import time
import io
from PIL import Image, UnidentifiedImageError

from flask import Flask, request, jsonify, render_template, session
import secrets

from emotion_detector import EmotionDetector
from music_recommender import recommend_songs
from therapist_service import TherapyRouteAdapter
from therapist_geolocation import geocode_therapist_locations
app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "false").lower() == "true",
    MAX_CONTENT_LENGTH=3 * 1024 * 1024,
)

SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 1000
MAX_MESSAGE_LENGTH = 2000
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_WIDTH = 1920
MAX_IMAGE_HEIGHT = 1080
MAX_IMAGE_PIXELS = 1920 * 1080
RATE_LIMIT_WINDOW_SECONDS = 60
CHAT_RATE_LIMIT = 10
EMOTION_RATE_LIMIT = 30

if not os.getenv("FLASK_SECRET_KEY"):
    print("[Security] FLASK_SECRET_KEY is not configured; using a temporary local key.")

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
_emotion_state_lock = threading.Lock()
_user_states = {}

def _get_user_state():
    user_id = session.get("user_id")

    if not user_id:
        user_id = secrets.token_urlsafe(32)
        session["user_id"] = user_id

    now = time.time()

    with _emotion_state_lock:
        expired_ids = [
            key for key, value in _user_states.items()
            if now - value.get("last_seen", now) > SESSION_TTL_SECONDS
        ]

        for key in expired_ids:
            _user_states.pop(key, None)

        state = _user_states.get(user_id)

        if state is None:
            if len(_user_states) >= MAX_SESSIONS:
                oldest_id = min(
                    _user_states,
                    key=lambda key: _user_states[key].get("last_seen", 0)
                )
                _user_states.pop(oldest_id, None)

            state = {
                "history": [],
                "emotion": None,
                "confidence": None,
                "emotion_updated_at": None,
                "last_seen": now,
                "rate_limits": {},
            }
            _user_states[user_id] = state
        else:
            state["last_seen"] = now

    return state

def _check_rate_limit(user_state, endpoint, limit):
    now = time.monotonic()

    with _emotion_state_lock:
        rate_limits = user_state.setdefault("rate_limits", {})
        timestamps = rate_limits.setdefault(endpoint, [])

        # Remove requests outside the rolling time window
        timestamps[:] = [
            timestamp
            for timestamp in timestamps
            if now - timestamp < RATE_LIMIT_WINDOW_SECONDS
        ]

        if len(timestamps) >= limit:
            retry_after = max(
                1,
                int(
                    RATE_LIMIT_WINDOW_SECONDS
                    - (now - timestamps[0])
                    + 0.999
                )
            )
            return False, retry_after

        timestamps.append(now)
        return True, 0


def _get_latest_emotion(user_state, max_age_seconds=30):
    """
    Return the latest webcam emotion if it is recent enough.
    """

    with _emotion_state_lock:

        if (
            user_state["emotion"] is None
            or user_state["emotion_updated_at"] is None
        ):
            return None

        age = time.time() - user_state["emotion_updated_at"]

        if age > max_age_seconds:
            return None

        return {
            "emotion": user_state["emotion"],
            "confidence": user_state["confidence"],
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

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-3.5-flash-lite:generateContent"
)
GEMINI_MODEL = "gemini-3.5-flash-lite"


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
    user_state=None,
):
    if user_state is None:
        raise ValueError("A visitor session state is required.")

    conversation_history = user_state["history"]

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return "Gemini API key is not configured."

    conversation_history.append({
        "role": "user",
        "content": message
    })

    history = conversation_history[-MAX_HISTORY_MESSAGES:]

    # Build the existing HackPrix emotion context.
    latest_emotion = (
        facial_emotion_result
        if facial_emotion_result is not None
        else _get_latest_emotion(user_state)
    )

    system_instruction = _SYSTEM_MESSAGE["content"].replace(
        "/no_think\n\n", ""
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
            "You receive emotion metadata, not the raw webcam image.\n"
            "Use it naturally when relevant to the user's request.\n"
            "For music recommendations, use this detected emotion "
            "unless the user explicitly specifies another mood.\n"
            "Do not unnecessarily ask the user what their mood is.\n"
            "A facial expression does not definitively establish "
            "the user's actual emotional state."
        )

        system_instruction += "\n\n" + emotion_context

    if forced_music_emotion is not None:
        system_instruction += (
            "\n\nIMPORTANT: This is a music request based on the "
            "user's current facial emotion. The application has "
            f"determined the emotion is {forced_music_emotion}. "
            "Use exactly this emotion for recommend_music."
        )

    # Convert existing conversation history to Gemini format.
    contents = []

    for item in history:
        role = "model" if item["role"] == "assistant" else "user"

        contents.append({
            "role": role,
            "parts": [{"text": item["content"]}]
        })

    # Convert the existing music tool declaration to Gemini format.
    music_function = MUSIC_TOOL["function"]

    tool_declaration = {
        "name": music_function["name"],
        "description": music_function["description"],
        "parameters": music_function["parameters"]
    }

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json"
    }

    payload = {
        "systemInstruction": {
            "parts": [{"text": system_instruction}]
        },
        "contents": contents,
        "tools": [{
            "functionDeclarations": [tool_declaration]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 400
        }
    }

    try:
        response = requests.post(
            GEMINI_API_URL,
            headers=headers,
            json=payload,
            timeout=120
        )

        response.raise_for_status()
        result = response.json()

        candidates = result.get("candidates", [])

        if not candidates:
            raise ValueError(
                "Gemini returned no response candidates."
            )

        candidate_content = candidates[0].get("content", {})
        parts = candidate_content.get("parts", [])

        function_call = next(
            (
                part["functionCall"]
                for part in parts
                if "functionCall" in part
            ),
            None
        )

        # Execute the existing music recommendation function if requested.
        if function_call is not None:
            tool_name = function_call.get("name")
            arguments = function_call.get("args", {})

            if tool_name != "recommend_music":
                raise ValueError(
                    f"Unsupported Gemini function: {tool_name!r}"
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

            # Send the function call and its result back to Gemini.
            follow_up_contents = contents + [
                candidate_content,
                {
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": "recommend_music",
                            "response": tool_result
                        }
                    }]
                }
            ]

            follow_up_payload = {
                "systemInstruction": {
                    "parts": [{"text": system_instruction}]
                },
                "contents": follow_up_contents,
                "generationConfig": {
                    "temperature": 0.7,
                    "maxOutputTokens": 400
                }
            }

            follow_up_response = requests.post(
                GEMINI_API_URL,
                headers=headers,
                json=follow_up_payload,
                timeout=120
            )

            follow_up_response.raise_for_status()
            result = follow_up_response.json()

            candidates = result.get("candidates", [])

            if not candidates:
                raise ValueError(
                    "Gemini returned no final response after music recommendation."
                )

            parts = candidates[0].get(
                "content", {}
            ).get("parts", [])

        # Extract the final text response.
        content = "\n".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and "text" in part
        ).strip()

        if not content:
            raise ValueError("Gemini returned an empty text response.")

        conversation_history.append({
            "role": "assistant",
            "content": content
        })

        conversation_history[:] = conversation_history[
            -MAX_HISTORY_MESSAGES:
        ]

        return content

    except requests.exceptions.RequestException as exc:
        if conversation_history and \
           conversation_history[-1]["role"] == "user":
            conversation_history.pop()

        print("Gemini API connection error:", repr(exc))

        status_code = getattr(
            getattr(exc, "response", None),
            "status_code",
            None
        )

        if status_code == 429:
            return (
                "Gemini's free-tier request limit has been reached. "
                "Please try again after the quota resets."
            )

        return "Sorry, I couldn't connect to the Gemini AI service."

    except Exception as exc:
        if conversation_history and \
           conversation_history[-1]["role"] == "user":
            conversation_history.pop()

        print("Gemini chatbot error:", repr(exc))

        return "Sorry, I couldn't process your message."


# ============================================================
# Routes
# ============================================================

@app.errorhandler(413)
def request_too_large(error):
    if request.path == "/emotion":
        return jsonify({
            "success": False,
            "error": "Image request is too large. Please try a smaller frame."
        }), 413

    return jsonify({
        "response": "Request is too large."
    }), 413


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

    user_state = _get_user_state()

    allowed, retry_after = _check_rate_limit(
        user_state, "chat", CHAT_RATE_LIMIT
    )

    if not allowed:
        return jsonify({
            "response": "You're sending messages too quickly. Please try again shortly.",
            "retry_after": retry_after
        }), 429, {"Retry-After": str(retry_after)}

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "response": "Invalid request format."
        }), 400

    raw_message = data.get("message")

    if not isinstance(raw_message, str):
        return jsonify({
            "response": "Please enter a valid text message."
        }), 400

    user_message = raw_message.strip()

    if not user_message:
        return jsonify({
            "response": "Please enter a message."
        }), 400

    if len(user_message) > MAX_MESSAGE_LENGTH:
        return jsonify({
            "response": f"Please keep messages under {MAX_MESSAGE_LENGTH} characters."
        }), 413

    intent = _detect_facial_emotion_intent(user_message)

    facial_emotion_result = None
    forced_music_emotion = None

    # ---------------------------------------------------------------
    # Reuse the latest emotion detected by the webcam pipeline.
    # No additional camera frame is required.
    # ---------------------------------------------------------------

    if intent["requires_facial_emotion"]:

        facial_emotion_result = _get_latest_emotion(user_state)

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
        forced_music_emotion=forced_music_emotion,
        user_state=user_state,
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
    user_state = _get_user_state()

    allowed, retry_after = _check_rate_limit(
        user_state, "emotion", EMOTION_RATE_LIMIT
    )

    if not allowed:
        return jsonify({
            "success": False,
            "error": "Too many emotion requests. Please wait before trying again.",
            "retry_after": retry_after
        }), 429, {"Retry-After": str(retry_after)}

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid request format."
            }), 400

        image_data = data.get("image")

        if not isinstance(image_data, str) or not image_data:
            return jsonify({
                "success": False,
                "error": "No image supplied."
            }), 400

        # Remove data URL prefix if present
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        # Strictly validate Base64 before decoding.
        try:
            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )
        except (ValueError, binascii.Error):
            return jsonify({
                "success": False,
                "error": "Invalid image encoding."
            }), 400

        if len(image_bytes) > MAX_IMAGE_BYTES:
            return jsonify({
                "success": False,
                "error": "Image is too large."
            }), 413

        # Validate image dimensions before allocating the decoded image
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                width, height = img.size

                if (
                    width <= 0
                    or height <= 0
                    or width > MAX_IMAGE_WIDTH
                    or height > MAX_IMAGE_HEIGHT
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    return jsonify({
                        "success": False,
                        "error": "Image dimensions exceed the allowed limit."
                    }), 413

                if img.format not in ("JPEG", "PNG", "WEBP"):
                    return jsonify({
                        "success": False,
                        "error": "Unsupported image format."
                    }), 400

                img.verify()

        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({
                "success": False,
                "error": "Invalid or corrupted image."
            }), 400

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
                user_state["emotion"] = None
                user_state["confidence"] = None
                user_state["emotion_updated_at"] = None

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
            user_state["emotion"] = emotion
            user_state["confidence"] = result["confidence"]
            user_state["emotion_updated_at"] = time.time()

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
            "error": "Emotion detection is temporarily unavailable."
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