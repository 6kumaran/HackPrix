import json
from pathlib import Path

files = [
    "jignesh_direct.json",
    "ayesha_profile_extracted.json",
    "ria_profile_extracted.json",
]

for filename in files:
    data = json.loads(Path(filename).read_text(encoding="utf-8"))

    print("\n" + "=" * 50)
    print("FILE:", filename)
    print("Name:", data.get("name"))
    print("Header title:", data.get("professional_title") or "(not found)")

    for field in [
        "services_offered",
        "works_with",
        "scope_of_practice",
        "professional_titles",
        "qualifications",
        "memberships",
        "service_areas",
    ]:
        values = data.get(field, [])
        print(f"{field}: {len(values)}")

    print("Online:", data.get("online_available"))
    print("In-person:", data.get("in_person"))
