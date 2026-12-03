import requests
import json

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3:8b"

TEST_TOOL = {
    "type": "function",
    "function": {
        "name": "recommend_music",
        "description": "Get real music recommendations based on the requested emotion or mood.",
        "parameters": {
            "type": "object",
            "required": ["emotion"],
            "properties": {
                "emotion": {
                    "type": "string",
                    "description": "The emotion or mood for which music should be recommended."
                }
            }
        }
    }
}

payload = {
    "model": OLLAMA_MODEL,
    "messages": [
        {
            "role": "system",
            "content": (
                "You are a friendly emotional music assistant. "
                "When the user asks for music recommendations, use the "
                "recommend_music tool instead of inventing song recommendations."
            )
        },
        {
            "role": "user",
            "content": "I'm feeling sad. Can you suggest some music to cheer me up?"
        }
    ],
    "tools": [TEST_TOOL],
    "stream": False,
    "think": False,
}

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=120
)

print("HTTP status:", response.status_code)
print()

data = response.json()

print("FULL RESPONSE:")
print(json.dumps(data, indent=2))

print()
print("TOOL CALLS:")

tool_calls = data.get("message", {}).get("tool_calls", [])

if tool_calls:
    for call in tool_calls:
        print(json.dumps(call, indent=2))
else:
    print("NO TOOL CALL WAS RETURNED.")