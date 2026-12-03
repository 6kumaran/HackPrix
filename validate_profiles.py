import json
from pathlib import Path

files = [
    "jignesh_direct.json",
    "ayesha_profile_extracted.json",
    "ria_profile_extracted.json",
]

list_fields = [
    "services_offered",
    "works_with",
    "expertise",
    "qualifications",
    "memberships",
    "service_areas",
]

for filename in files:
    path = Path(filename)
    print("\n" + "=" * 55)
    print("FILE:", filename)

    if not path.exists():
        print("MISSING FILE")
        continue

    data = json.loads(path.read_text(encoding="utf-8"))
    print("Name:", data.get("name", "MISSING"))
    print("Title:", data.get("professional_title", "MISSING"))

    for field in list_fields:
        value = data.get(field)
        count = len(value) if isinstance(value, list) else 0
        print(f"{field}: {count} entries")

    print("Online:", data.get("online_available"))
    print("In-person:", data.get("in_person"))
    print("Profile URL:", data.get("profile_url", "MISSING"))