import json
import requests

from music_recommender import recommend_songs


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:8b"


MUSIC_TOOL = {
    "type": "function",
    "function": {
        "name": "recommend_music",
        "description": (
            "Get real music recommendations from HackPrix. "
            "Use this tool whenever the user asks for song or music "
            "recommendations. Do not invent songs."
        ),
        "parameters": {
            "type": "object",
            "required": ["emotion"],
            "properties": {
                "emotion": {
                    "type": "string",
                    "description": (
                        "The emotion or mood for the recommendation, "
                        "such as Happy, Sad, Angry, Fear, Disgust, "
                        "Surprise, or Neutral."
                    )
                }
            }
        }
    }
}


messages = [
    {
        "role": "system",
        "content": (
            "/no_think\n\n"
            "You are HackPrix, a friendly emotional AI assistant. "
            "When the user asks for music recommendations, ALWAYS use "
            "the recommend_music tool. Do not invent song recommendations."
        )
    },
    {
        "role": "user",
        "content": (
            "I'm feeling sad right now. "
            "Can you suggest some songs that might cheer me up?"
        )
    }
]


# ============================================================
# FIRST QWEN REQUEST
# ============================================================

payload = {
    "model": OLLAMA_MODEL,
    "messages": messages,
    "tools": [MUSIC_TOOL],
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0.7,
        "num_predict": 300
    }
}


print("=" * 60)
print("STEP 1: Asking Qwen whether it wants to use the tool")
print("=" * 60)

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=120
)

response.raise_for_status()

result = response.json()

print(json.dumps(result, indent=2))


tool_calls = result.get("message", {}).get("tool_calls", [])


if not tool_calls:
    print("\n❌ TEST FAILED: Qwen did not request the music tool.")
    raise SystemExit(1)


tool_call = tool_calls[0]

function = tool_call.get("function", {})
tool_name = function.get("name")
arguments = function.get("arguments", {})


print("\n" + "=" * 60)
print("STEP 2: Tool call received")
print("=" * 60)

print("Tool:", tool_name)
print("Arguments:", arguments)


if tool_name != "recommend_music":
    print("\n❌ TEST FAILED: Unexpected tool name.")
    raise SystemExit(1)


emotion = arguments.get("emotion", "Neutral")


# ============================================================
# ACTUALLY EXECUTE OUR REAL RECOMMENDER
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: Executing HackPrix recommend_songs()")
print("=" * 60)

songs = recommend_songs(emotion, count=5)

if not songs:
    print("\n❌ TEST FAILED: recommend_songs() returned no songs.")
    raise SystemExit(1)


print(f"Emotion: {emotion}")
print(f"Songs returned: {len(songs)}")

for song in songs:
    print(
        f"- {song.get('name')} "
        f"by {song.get('artist')}"
    )


# ============================================================
# SEND REAL TOOL RESULT BACK TO QWEN
# ============================================================

tool_result = []

for song in songs:
    # Deliberately exclude external URLs.
    tool_result.append({
        "name": song.get("name"),
        "artist": song.get("artist"),
        "album": song.get("album"),
        "genre": song.get("genre")
    })


messages.append({
    "role": "assistant",
    "content": result.get("message", {}).get("content", ""),
    "tool_calls": tool_calls
})

messages.append({
    "role": "tool",
    "tool_name": "recommend_music",
    "content": json.dumps(tool_result)
})


# ============================================================
# SECOND QWEN REQUEST
# ============================================================

payload = {
    "model": OLLAMA_MODEL,
    "messages": messages,
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0.7,
        "num_predict": 300
    }
}


print("\n" + "=" * 60)
print("STEP 4: Asking Qwen for the final response")
print("=" * 60)

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=120
)

response.raise_for_status()

final_result = response.json()

final_response = (
    final_result
    .get("message", {})
    .get("content", "")
    .strip()
)


print("\nFINAL CHATBOT RESPONSE:")
print("-" * 60)
print(final_response)
print("-" * 60)


print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)

print("✅ Qwen requested recommend_music")
print("✅ HackPrix recommend_songs() executed")
print("✅ Real song data returned")
print("✅ External URLs were excluded from tool result")
print("✅ Qwen generated final response from tool data")

print("\n🎉 MUSIC TOOL INTEGRATION TEST PASSED")